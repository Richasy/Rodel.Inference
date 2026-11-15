// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference.Runtime.LlamaCpp;

/// <summary>
/// What one token costs in each of a model's KV caches.
/// </summary>
/// <param name="KvElementsPerToken">Key and value elements per token, over full-context blocks.</param>
/// <param name="SwaKvElementsPerToken">The same, over sliding-window blocks.</param>
/// <param name="Window">The sliding window in tokens, or zero when no block slides.</param>
/// <param name="SlidingLayerCount">How many cached blocks slide.</param>
/// <param name="HeadCountKv">
/// The KV head count of the full-context blocks. Not used to size anything — the sums above already
/// are — but it is a real number about the model, and the published index carries it for readers
/// written before the sums existed.
/// </param>
internal readonly record struct KvGeometryResult(
    ulong KvElementsPerToken,
    ulong SwaKvElementsPerToken,
    int Window,
    int SlidingLayerCount,
    int HeadCountKv);

/// <summary>
/// Sums a model's per-token key/value cost, block by block.
/// </summary>
/// <remarks>
/// <para>
/// Summing rather than multiplying a single width by a single count is what makes this exact. Real
/// models vary their attention geometry between blocks, and the scalar form has to pick one value:
/// <c>gemma-4-12B</c> declares <c>attention.head_count_kv</c> as
/// <c>[8, 8, 8, 8, 8, 1, ...]</c> — eight heads on its sliding blocks, one on its full-attention
/// blocks — so taking the maximum charges the expensive full-context blocks eight times over.
/// </para>
/// <para>
/// The two sums are kept apart because the caches they feed hold a different number of tokens:
/// <c>llama_kv_cache_iswa</c> allocates one cache of <c>n_ctx</c> cells and another of roughly the
/// window (<c>src/llama-kv-cache-iswa.cpp:69-73</c>).
/// </para>
/// <para>
/// Verified to the byte against a real load of <c>gemma-4-12B</c> at 32768:
/// <c>8 x 1 x (512+512) x 32768 x 2 = 512.00 MiB</c> and
/// <c>40 x 8 x (256+256) x 4608 x 2 = 1440.00 MiB</c>, which are exactly the two
/// <c>CUDA0 KV buffer size</c> lines the worker printed.
/// </para>
/// </remarks>
internal static class KvGeometry
{
    /// <summary>
    /// Reads the per-token cost of each cache.
    /// </summary>
    /// <param name="metadata">The parsed header.</param>
    /// <param name="blockCount">The model's block count.</param>
    /// <param name="attentionLayers">How many blocks hold a KV cache rather than a recurrent state.</param>
    /// <param name="keyLength">Per-head key width of the full-attention blocks.</param>
    /// <param name="valueLength">Per-head value width of the full-attention blocks.</param>
    /// <returns>The per-token costs.</returns>
    public static KvGeometryResult Read(
        GgufMetadata metadata,
        int blockCount,
        int attentionLayers,
        long keyLength,
        long valueLength)
    {
        ArgumentNullException.ThrowIfNull(metadata);

        if (attentionLayers <= 0)
        {
            return default;
        }

        var layout = SwaLayout.Read(metadata, blockCount);

        // A sliding block may carry its own head widths. Absent, it uses the same ones as the rest,
        // which is what llama.cpp's n_embd_head_k(il) falls back to.
        var swaKeyLength = metadata.GetInt64("attention.key_length_swa") ?? keyLength;
        var swaValueLength = metadata.GetInt64("attention.value_length_swa") ?? valueLength;

        var heads = metadata.GetInt64Array("attention.head_count_kv");
        var uniformHeads = metadata.GetInt64OrMax("attention.head_count_kv")
            ?? metadata.GetInt64OrMax("attention.head_count")
            ?? 0;

        var full = 0UL;
        var sliding = 0UL;
        var slidingLayers = 0;
        var fullHeads = 0L;

        // A hybrid model's recurrent blocks are the ones without a cache, and they are the trailing
        // ones only by convention — but the count is all this has, so it takes the leading blocks.
        // For a model that is both hybrid and sliding the two would have to be intersected per
        // block, which no artifact available here exhibits.
        var cachedLayers = Math.Min(attentionLayers, layout.CachedBlocks);

        for (var i = 0; i < blockCount && i < cachedLayers; i++)
        {
            var blockHeads = heads is not null && i < heads.Count ? heads[i] : uniformHeads;
            if (blockHeads <= 0)
            {
                // Zero KV heads is how a hybrid model marks a recurrent block; it holds no cache and
                // is already excluded from the attention count.
                continue;
            }

            var slides = layout.Any && i < layout.IsSliding.Count && layout.IsSliding[i];

            if (slides)
            {
                sliding = checked(sliding + ((ulong)(swaKeyLength + swaValueLength) * (ulong)blockHeads));
                slidingLayers++;
            }
            else
            {
                full = checked(full + ((ulong)(keyLength + valueLength) * (ulong)blockHeads));
                fullHeads = Math.Max(fullHeads, blockHeads);
            }
        }

        return new KvGeometryResult(
            full,
            sliding,
            slidingLayers > 0 ? layout.Window : 0,
            slidingLayers,
            (int)(fullHeads > 0 ? fullHeads : uniformHeads));
    }
}
