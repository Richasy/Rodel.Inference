// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference.Runtime.LlamaCpp;

/// <summary>
/// Which of a model's blocks attend over a sliding window rather than the whole context.
/// </summary>
/// <param name="IsSliding">One flag per block, true where the block is sliding-window.</param>
/// <param name="Window">The window in tokens, or zero when the model has no sliding layers.</param>
/// <param name="CachedBlocks">
/// How many leading blocks hold a KV cache at all. Equal to the block count for almost every model.
/// </param>
internal sealed record SwaPattern(IReadOnlyList<bool> IsSliding, int Window, int CachedBlocks)
{
    /// <summary>A model where every block attends over the whole context.</summary>
    /// <param name="blockCount">The model's block count.</param>
    /// <returns>The pattern.</returns>
    public static SwaPattern None(int blockCount) =>
        new(new bool[Math.Max(blockCount, 0)], 0, Math.Max(blockCount, 0));

    /// <summary>Whether any block slides.</summary>
    public bool Any => Window > 0 && IsSliding.Any(sliding => sliding);
}

/// <summary>
/// Reads a model's interleaved sliding-window attention layout from its header.
/// </summary>
/// <remarks>
/// <para>
/// A sliding layer's cache holds the window rather than the context, so on a long-context model it
/// is one to two orders of magnitude smaller. Measured on <c>gemma-4-12B</c> at its trained 262144
/// context: charging every block the full context predicts <b>192 GB</b> where the real allocation
/// is about <b>5.4 GB</b>. ollama has the identical defect open as
/// <see href="https://github.com/ollama/ollama/issues/16958">#16958</see>, with a measured
/// over-estimate of 18.8x at 128k on Gemma 4 26B.
/// </para>
/// <para>
/// <b>Where the layout comes from.</b> llama.cpp reads
/// <c>attention.sliding_window_pattern</c> as either a per-block boolean array or a scalar period,
/// and when the file carries neither it falls back to a constant compiled into the architecture's
/// loader. Measured against real artifacts, the fallback is the normal case rather than the
/// exception: <c>ggml-org/gemma-3-4b-it-GGUF</c> and <c>bartowski/gemma-2-2b-it-GGUF</c> both carry
/// <c>attention.sliding_window</c> and <b>no pattern key at all</b>. Reading only what the file
/// states would therefore leave the whole Gemma family — the most common sliding-window models
/// there are — over-estimated.
/// </para>
/// <para>
/// So the periods below mirror llama.cpp's constants, each cited to the loader it came from. This is
/// a table that can go stale, and the failure mode is chosen accordingly: an architecture absent
/// from it is read as having no sliding layers, which over-estimates exactly as this project did
/// before, rather than under-estimating into an out-of-memory failure.
/// </para>
/// <para>
/// The <em>mechanism</em> is not mirrored on faith. <c>set_swa_pattern</c>
/// (<c>src/llama-hparams.cpp:8</c>) computes
/// <c>is_swa[il] = period == 0 || (il % period &lt; period - 1)</c>, and <c>gemma4</c> publishes its
/// layout as an explicit array — <c>[true, true, true, true, true, false, ...]</c> — which is that
/// formula at period 6, confirming it against a real file.
/// </para>
/// </remarks>
internal static class SwaLayout
{
    /// <summary>How an architecture lays out its sliding layers when the file does not say.</summary>
    /// <param name="Period">
    /// The repeat length. Zero means every block slides; one means none does.
    /// </param>
    /// <param name="DenseFirst">
    /// Whether the full-attention block leads the group. False puts it last, which is llama.cpp's
    /// default and what <c>gemma4</c>'s published array shows.
    /// </param>
    /// <param name="DefaultWindow">
    /// A window the loader assumes when the file omits one, or zero when the file must supply it.
    /// </param>
    /// <param name="CachedBlocks">
    /// How many leading blocks hold a KV cache, or null for all of them. Only <c>gemma3n</c> limits
    /// it (<c>hparams.n_layer_kv_from_start = 20</c>), and <c>llama_hparams::has_kv</c> is the gate.
    /// </param>
    /// <param name="OnlyWhenBlockCount">
    /// A block count the layout applies to, or null for any. <c>exaone4</c> enables sliding windows
    /// only for its 64-block variant.
    /// </param>
    private readonly record struct Fallback(
        int Period,
        bool DenseFirst = false,
        int DefaultWindow = 0,
        int? CachedBlocks = null,
        int? OnlyWhenBlockCount = null);

    /// <summary>
    /// The compiled-in layouts, each read from the architecture's own loader in <c>src/models/</c>.
    /// </summary>
    private static readonly Dictionary<string, Fallback> Fallbacks = new(StringComparer.Ordinal)
    {
        // gemma2.cpp: n_swa = 4096, swa_period = 2
        ["gemma2"] = new(2, DefaultWindow: 4096),

        // gemma3.cpp: swa_period = 6, sliding windows only when the file declares a window
        ["gemma3"] = new(6),

        // gemma3n.cpp: swa_period = 5, and n_layer_kv_from_start = 20
        ["gemma3n"] = new(5, CachedBlocks: 20),

        // cohere2.cpp: swa_period = 4
        ["cohere2"] = new(4),

        // cohere2moe.cpp: swa_period = 4, set_swa_pattern(swa_period, true)
        ["cohere2moe"] = new(4, DenseFirst: true),

        // exaone4.cpp: only the 64-block variant, n_swa = 4096, swa_period = 4
        ["exaone4"] = new(4, DefaultWindow: 4096, OnlyWhenBlockCount: 64),

        // exaone-moe.cpp: n_swa = 128, swa_period = 4
        ["exaone-moe"] = new(4, DefaultWindow: 128),

        // openai-moe.cpp (gpt-oss): swa_period = 2
        ["openai-moe"] = new(2),

        // llama4.cpp: swa_period = 4, "3 chunked - 1 full". The chunked window still gets the
        // reduced cache: create_memory routes every non-NONE swa_type to llama_kv_cache_iswa.
        ["llama4"] = new(4, DefaultWindow: 8192),

        // olmo2.cpp: swa_period = 4
        ["olmo2"] = new(4),

        // smallthinker.cpp: n_swa forced to 4096, set_swa_pattern(swa_period, true)
        ["smallthinker"] = new(4, DenseFirst: true, DefaultWindow: 4096),

        // laguna.cpp: set_swa_pattern(swa_period, /*dense_first=*/true)
        ["laguna"] = new(4, DenseFirst: true),

        // plamo3.cpp: swa_period = 8
        ["plamo3"] = new(8),

        // afmoe.cpp: swa_period = 4
        ["afmoe"] = new(4),

        // mellum.cpp: swa_period = 4
        ["mellum"] = new(4),

        // deepseek4.cpp: set_swa_pattern(0) — every block slides
        ["deepseek4"] = new(0),
    };

    /// <summary>
    /// Architectures that carry a sliding-window key their loader deliberately ignores.
    /// </summary>
    /// <remarks>
    /// <c>phi3.cpp</c> forces <c>swa_type = NONE</c> and <c>n_swa = 0</c> above a comment saying the
    /// conversion scripts populate the key wrongly. Believing the file here would under-estimate a
    /// model that really does hold a full cache on every block.
    /// </remarks>
    private static readonly HashSet<string> Disabled = new(StringComparer.Ordinal) { "phi3" };

    /// <summary>
    /// Reads the sliding-window layout.
    /// </summary>
    /// <param name="metadata">The parsed header.</param>
    /// <param name="blockCount">The model's block count.</param>
    /// <returns>The layout, or one with no sliding blocks.</returns>
    public static SwaPattern Read(GgufMetadata metadata, int blockCount)
    {
        ArgumentNullException.ThrowIfNull(metadata);

        if (blockCount <= 0 || blockCount > GgufModelInspector.MaxBlockCount)
        {
            return SwaPattern.None(0);
        }

        if (Disabled.Contains(metadata.Architecture))
        {
            return SwaPattern.None(blockCount);
        }

        var known = Fallbacks.TryGetValue(metadata.Architecture, out var fallback);

        if (known && fallback.OnlyWhenBlockCount is { } required && required != blockCount)
        {
            return SwaPattern.None(blockCount);
        }

        // The window is what activates sliding attention at all: no loader synthesizes a non-zero
        // one except the handful that declare a default beside it.
        var window = (int)Math.Clamp(
            metadata.GetInt64("attention.sliding_window") ?? 0, 0, int.MaxValue);

        if (window == 0 && known)
        {
            window = fallback.DefaultWindow;
        }

        if (window <= 0)
        {
            return SwaPattern.None(blockCount);
        }

        var cached = Math.Clamp(known ? fallback.CachedBlocks ?? blockCount : blockCount, 0, blockCount);

        // An explicit per-block map wins, and needs no table at all.
        if (metadata.GetInt64Array("attention.sliding_window_pattern") is { } map && map.Count >= blockCount)
        {
            var explicitly = new bool[blockCount];
            for (var i = 0; i < blockCount; i++)
            {
                explicitly[i] = map[i] != 0;
            }

            return new SwaPattern(explicitly, window, cached);
        }

        // Then a scalar period from the file, and only then the compiled-in one.
        var declared = metadata.GetInt64("attention.sliding_window_pattern");
        int period;

        if (declared is { } scalar and >= 0 and <= int.MaxValue)
        {
            period = (int)scalar;
        }
        else if (known)
        {
            period = fallback.Period;
        }
        else
        {
            return SwaPattern.None(blockCount);
        }

        return new SwaPattern(Expand(period, fallback.DenseFirst && known, blockCount), window, cached);
    }

    /// <summary>
    /// Expands a period into one flag per block, exactly as <c>set_swa_pattern</c> does.
    /// </summary>
    /// <param name="period">The repeat length.</param>
    /// <param name="denseFirst">Whether the full-attention block leads the group.</param>
    /// <param name="blockCount">The model's block count.</param>
    /// <returns>One flag per block.</returns>
    private static bool[] Expand(int period, bool denseFirst, int blockCount)
    {
        var sliding = new bool[blockCount];

        for (var i = 0; i < blockCount; i++)
        {
            sliding[i] = period == 0
                || (denseFirst ? i % period != 0 : i % period < period - 1);
        }

        return sliding;
    }
}
