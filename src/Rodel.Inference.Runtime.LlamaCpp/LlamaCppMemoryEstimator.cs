// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference.Runtime.LlamaCpp;

/// <summary>
/// Predicts what loading a GGUF model will cost, without loading it.
/// </summary>
/// <remarks>
/// <para>
/// <b>Why this exists when llama.cpp fits parameters itself.</b> Upstream's <c>--fit</c> is
/// authoritative but it answers exactly one question, about one model, by opening it - roughly a
/// second and a child process each time. Choosing between a dozen hypothetical configurations, or
/// deciding which of several resident models to evict, needs an answer in microseconds and without
/// side effects. This is that answer; upstream remains the one that enforces it.
/// </para>
/// <para>
/// <b>Why there is no safety factor.</b> Padding an estimate looks free and is not. ollama
/// <see href="https://github.com/ollama/ollama/issues/17099">#17099</see> is a 1.2 GiB
/// over-estimate that pushed a model just past a 24 GB card, spilled a tenth of it to the CPU and
/// cost 33.8 -&gt; 4.7 tokens per second, a sevenfold loss; ollama
/// <see href="https://github.com/ollama/ollama/issues/9987">#9987</see> is upstream recording the
/// same failure against itself. The margin a caller wants held back is therefore an explicit
/// argument, not a constant hidden in here.
/// </para>
/// </remarks>
public static class LlamaCppMemoryEstimator
{
    /// <summary>
    /// The memory a backend keeps for itself on every device it touches.
    /// </summary>
    /// <remarks>
    /// A CUDA context, the backend's own scratch allocations and the driver's bookkeeping exist
    /// before a single weight is copied. ollama reserves 457 MiB per GPU for the same reason
    /// (<c>ollama/ml/device.go</c>); the number is charged per device rather than once, because two
    /// cards pay it twice.
    /// </remarks>
    public const ulong PerDeviceOverheadBytes = 457UL * 1024 * 1024;

    /// <summary>
    /// The physical batch a graph is sized for when the caller does not choose a smaller one.
    /// </summary>
    /// <remarks>
    /// The compute buffer follows <c>n_ubatch</c>, not <c>n_batch</c>: llama.cpp defaults the
    /// logical batch to 2048 and the physical batch to 512, and it is the physical one the graph is
    /// allocated for. Sizing from the logical default would overstate the buffer fourfold.
    /// </remarks>
    public const int DefaultPhysicalBatch = 512;

    /// <summary>
    /// The sequence count <c>llama-server</c> chooses in its automatic mode.
    /// </summary>
    /// <remarks>
    /// Its own default is auto rather than one (<c>common/arg.cpp</c>:
    /// <c>params.n_parallel = -1</c>), and auto resolves to four slots with a unified cache
    /// (<c>tools/server/server.cpp</c>). It matters only for a hybrid model's recurrent state, which
    /// is charged per sequence; the KV cache is unified and is not multiplied by it.
    /// </remarks>
    public const int DefaultParallelSequences = 4;

    // Measured, not chosen. Loading Qwen3-0.6B-Q4_0 (n_embd 1024) and varying the physical batch
    // gives a compute buffer exactly linear in it:
    //   ubatch  128 ->   7.50 MiB
    //   ubatch  512 ->  30.01 MiB
    //   ubatch 2048 -> 120.04 MiB
    // which is 15 f32 activations of n_embd per token in every case. The graph differs by
    // architecture so this is an approximation, and it is the smallest of the three terms and the
    // first that reconciliation corrects - but it comes from a real allocation, not from taste.
    private const ulong ActivationTensorsPerToken = 15;

    /// <summary>
    /// Predicts the footprint of a load and where it lands.
    /// </summary>
    /// <param name="model">The inspected model.</param>
    /// <param name="options">The load options to evaluate.</param>
    /// <param name="hardware">The target hardware.</param>
    /// <param name="marginBytes">
    /// Memory to leave free on each device. Zero prices the load exactly; a caller that wants room
    /// for another consumer says so here, where the choice is visible.
    /// </param>
    /// <returns>The predicted footprint and where it lands.</returns>
    public static MemoryEstimate Estimate(
        ModelInfo model,
        ModelLoadOptions options,
        HardwareProfile hardware,
        ulong marginBytes = 0)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(options);
        ArgumentNullException.ThrowIfNull(hardware);
        LlamaServerArguments.ValidateOptions(options);

        var context = ResolveContextLength(model, options);

        var layers = Math.Max(model.BlockCount, 1);
        var budgets = DeviceBudgets(hardware, options.DeviceIds, marginBytes);
        var requested = Math.Clamp(options.GpuLayers ?? layers, 0, layers);

        // Under llama.cpp's default --lazy-mode auto, tensors above 4 GiB marked for lazy read
        // (such as per_layer_token_embd.weight) are faulted on demand from disk rather than held in
        // memory. Disabled projectors are never loaded; host-placed projectors remain in total and
        // host memory while staying out of the accelerator layer budget.
        var weights = model.FileSizeBytes - Math.Min(model.FileSizeBytes, model.LazyWeightsBytes);
        if (options.ProjectorMode == ProjectorMode.Disabled)
        {
            weights -= Math.Min(weights, model.ProjectorWeightsBytes);
        }

        var hostProjector = options.ProjectorMode == ProjectorMode.Host
            ? Math.Min(weights, model.ProjectorWeightsBytes)
            : 0UL;
        var deviceEligibleWeights = weights - hostProjector;

        var kvCache = KvCacheBytes(model, options, context);
        var compute = ComputeBufferBytes(model, options.BatchSize);
        var total = checked(weights + kvCache + compute);
        var deviceTotal = checked(deviceEligibleWeights + kvCache + compute);

        var placed = PlaceLayers(deviceEligibleWeights, kvCache, compute, layers, requested, budgets);

        // A per-layer share is a division and loses a remainder. When every layer is placed, charge
        // the exact device-eligible total instead, so a full offload never reports a spill of bytes
        // that are only an artefact of the rounding.
        var perLayer = PerLayerBytes(deviceEligibleWeights, kvCache, layers);
        var deviceBytes = placed switch
        {
            0 => 0UL,
            _ when placed == layers => deviceTotal,
            _ => (perLayer * (ulong)placed) + compute,
        };

        var estimate = new MemoryEstimate(
            weights,
            kvCache,
            compute,
            deviceBytes,
            total - Math.Min(deviceBytes, total),
            placed)
        {
            // The n-gram lookup grows with sequence history; the target estimate is a known floor.
            IsComplete = options.Speculation is null && options.MoeExpertCache is null,
            HostProjectorBytes = hostProjector,
        };
        if (options.Speculation is { Mode: not SpeculativeMode.NgramSimple } || options.MoeExpertCache is not null)
        {
            var draftKv = options.Speculation is { Mode: SpeculativeMode.DraftSimple } && model.DraftInfo is { } draft
                ? KvCacheBytes(draft, options with { KvCacheType = KvCacheType.F16 }, context) : 0;
            if (options.MoeExpertCache is not null && model.ExpertCount == 0)
                throw new ArgumentException("MoE expert caching requires an MoE model.", nameof(options));
            return estimate with
            {
                WeightsBytes = checked(weights + model.DraftWeightsBytes),
                KvCacheBytes = checked(kvCache + draftKv),
                // Expert redistribution and two contexts cannot spend the same free-device budget twice.
                DeviceBytes = 0,
                HostBytes = 0,
                IsPlacementKnown = false,
                IsComplete = false,
            };
        }

        return estimate;
    }

    /// <summary>
    /// Resolves the context length a load will actually use.
    /// </summary>
    /// <param name="model">The inspected model.</param>
    /// <param name="options">The load options.</param>
    /// <returns>The context length in tokens.</returns>
    /// <remarks>
    /// An unset context length means the model's trained length, not "as much as memory allows".
    /// Deriving a default from free VRAM is what made <c>-c 0</c> stop meaning what it said in
    /// llama.cpp <see href="https://github.com/ggml-org/llama.cpp/issues/18376">#18376</see>, and
    /// what made VRAM-tiered defaults exhaust VRAM in ollama
    /// <see href="https://github.com/ollama/ollama/issues/14116">#14116</see>. A default that
    /// depends on the machine cannot be reasoned about or reproduced.
    /// </remarks>
    public static int ResolveContextLength(ModelInfo model, ModelLoadOptions options)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(options);

        return options.ContextLength is { } requested and > 0 ? requested : model.TrainedContextLength;
    }

    /// <summary>
    /// Predicts the key/value cache, and the recurrent state a hybrid model holds beside it.
    /// </summary>
    /// <param name="model">The inspected model.</param>
    /// <param name="options">The load options.</param>
    /// <param name="context">The resolved context length.</param>
    /// <returns>Cache size in bytes.</returns>
    /// <remarks>
    /// <para>
    /// The cache is sized by the context length alone. Concurrent sequences do <em>not</em> multiply
    /// it: llama.cpp treats <c>--ctx-size</c> as the total cache and divides it among slots, so
    /// <c>--parallel 8</c> at <c>--ctx-size 40960</c> gives each sequence 5120 tokens of the same
    /// allocation rather than allocating eight times as much
    /// (<c>llama-context.cpp</c>: <c>n_ctx_seq = kv_unified ? n_ctx : n_ctx / n_seq_max</c>).
    /// Allocating <c>-np</c> times too much for a hybrid model was a real upstream defect, llama.cpp
    /// <see href="https://github.com/ggml-org/llama.cpp/pull/19559">#19559</see>.
    /// </para>
    /// <para>
    /// <b>Only the attention blocks are charged.</b> A hybrid model interleaves them with blocks
    /// holding a fixed recurrent state, and charging a cache to all of them overstates the model
    /// enormously: measured on Qwen3.5-9B at its trained 262144 context, all 32 blocks predicts
    /// 32.0 GB where the 8 attention blocks really allocate <c>CUDA0 KV buffer size = 8192.00 MiB</c>.
    /// ollama fixed the same defect in <see href="https://github.com/ollama/ollama/pull/12186">#12186</see>
    /// — "the default logic assumes full attention for all layers", 37 GB to 8.0 GB on granite4 —
    /// and <see href="https://github.com/ollama/ollama/issues/12692">#12692</see> is a user refused a
    /// model that runs, because the estimate said it did not fit.
    /// </para>
    /// <para>
    /// <b>Sliding-window blocks are charged the window, not the context.</b> An interleaved model
    /// keeps two caches — <c>llama_kv_cache_iswa</c> allocates one of <c>n_ctx</c> cells and another
    /// of roughly the window — and charging both at the context is an error that grows with it.
    /// Measured on <c>gemma-4-12B</c> at its trained 262144: the whole-context reading predicts
    /// <b>192 GB</b> against a real <b>5.4 GB</b>, reporting a model that loads whole on a 24 GB card
    /// as needing 199 GB. ollama has the identical defect open as
    /// <see href="https://github.com/ollama/ollama/issues/16958">#16958</see>, measured at 18.8x on
    /// Gemma 4 26B at 128k.
    /// </para>
    /// <para>
    /// Verified against a real load of Qwen3-0.6B-Q4_0 at 40960 tokens, which reports
    /// <c>llama_kv_cache: size = 4480.00 MiB (40960 cells, 28 layers, 1/1 seqs)</c> and is what this
    /// returns to the byte; and against <c>gemma-4-12B</c> at 32768, whose two caches report
    /// 512.00 MiB and 1440.00 MiB.
    /// </para>
    /// </remarks>
    public static ulong KvCacheBytes(ModelInfo model, ModelLoadOptions options, int context)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(options);

        // Quantized caches are packed in 32-element blocks carrying a 16-bit scale, so the cost per
        // element is the quantized width plus the amortised scale, not the width alone.
        var numerator = options.KvCacheType switch
        {
            KvCacheType.Q8_0 => 34UL,
            KvCacheType.Q4_0 => 18UL,
            KvCacheType.F8_E4M3 => 32UL,
            _ => 64UL,
        };

        var cells = ResolveCells(model, options, context);

        var cache = checked(
            (model.KvElementsPerToken * cells.Base * numerator / 32)
            + (model.SwaKvElementsPerToken * cells.Sliding * numerator / 32));

        return checked(cache + RecurrentStateBytes(model, options));
    }

    /// <summary>
    /// How many cells each cache holds.
    /// </summary>
    /// <param name="Base">Cells in the full-context cache, across every stream.</param>
    /// <param name="Sliding">Cells in the sliding-window cache, across every stream.</param>
    internal readonly record struct CacheCells(ulong Base, ulong Sliding);

    /// <summary>
    /// Resolves how many cells each cache will hold.
    /// </summary>
    /// <param name="model">The inspected model.</param>
    /// <param name="options">The load options.</param>
    /// <param name="context">The resolved context length.</param>
    /// <returns>The cell counts.</returns>
    /// <remarks>
    /// <para>
    /// The worker always passes the configured count, including the default of one. A positive
    /// <c>--parallel</c> leaves <c>kv_unified</c> at its default of
    /// <c>false</c> (<c>common/common.h:574</c>), and then each of the N streams holds
    /// <c>n_ctx / N</c> cells (<c>src/llama-context.cpp:287-290</c>). Only an explicit automatic
    /// value (-1) takes the backend's unified-cache branch.
    /// </para>
    /// <para>
    /// The full-context total is <c>n_ctx</c> either way, which is what the measurement behind
    /// "concurrency is not a memory lever" found. The sliding total is not: unified, it is one
    /// window-sized cache shared by all four; split, it is a smaller one per stream, and the
    /// product is larger.
    /// </para>
    /// </remarks>
    internal static CacheCells ResolveCells(ModelInfo model, ModelLoadOptions options, int context)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(options);

        var total = (ulong)Math.Max(context, 0);
        var sequences = (ulong)ResolveSequenceCount(options);
        var unified = options.ParallelSequences < 0;

        var perStream = unified ? total : Pad(total / Math.Max(sequences, 1), CachePadding);
        var streams = unified ? 1UL : sequences;

        if (model.SwaKvElementsPerToken == 0 || model.SlidingWindow <= 0)
        {
            return new CacheCells(perStream * streams, 0);
        }

        // src/llama-kv-cache-iswa.cpp:73 — the sliding cache holds the window across whichever
        // sequences share it, plus one physical batch, rounded up. It never exceeds the base cache,
        // which is what makes a short context fall back to holding everything.
        var batch = (ulong)Math.Min(
            options.BatchSize is { } requested and > 0 ? requested : DefaultPhysicalBatch,
            DefaultPhysicalBatch);

        var window = (ulong)model.SlidingWindow * (unified ? sequences : 1UL);
        var sliding = Pad(Math.Min(perStream, window + batch), CachePadding);

        return new CacheCells(perStream * streams, sliding * streams);
    }

    /// <summary>
    /// The alignment every cache size is rounded up to.
    /// </summary>
    /// <remarks>
    /// A literal in <c>src/llama-kv-cache-iswa.cpp:73</c>, added for performance under
    /// <see href="https://github.com/ggml-org/llama.cpp/issues/17037">llama.cpp#17037</see> rather
    /// than derived from the backend, so it is mirrored as a literal too.
    /// </remarks>
    private const ulong CachePadding = 256;

    private static ulong Pad(ulong value, ulong alignment) =>
        (value + alignment - 1) & ~(alignment - 1);

    /// <summary>
    /// Predicts the recurrent state a hybrid model's non-attention blocks hold.
    /// </summary>
    /// <param name="model">The inspected model.</param>
    /// <param name="options">The load options.</param>
    /// <returns>State size in bytes, or zero for an ordinary transformer.</returns>
    /// <remarks>
    /// <para>
    /// This is the one term that scales with the sequence count and not with the context: the
    /// recurrent memory allocates one cell per sequence (<c>llama-memory-recurrent.cpp</c>), where
    /// the KV cache allocates one per token. It is reported as its own <c>RS buffer size</c> by the
    /// worker and is folded into the cache term rather than surfaced separately, because the
    /// measurement this is reconciled against does not separate it either. That is also why it is
    /// not public: it is a component of one term, not a term of its own.
    /// </para>
    /// <para>
    /// Verified against a real load of Qwen3.5-9B, whose 24 recurrent blocks report
    /// <c>RS buffer size = 201.00 MiB (4 cells, 32 layers, 4 seqs)</c>, which is what this returns.
    /// </para>
    /// </remarks>
    internal static ulong RecurrentStateBytes(ModelInfo model, ModelLoadOptions options)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(options);

        if (model.RecurrentStateBytes == 0)
        {
            return 0;
        }

        return checked(model.RecurrentStateBytes * (ulong)ResolveSequenceCount(options));
    }

    /// <summary>
    /// Resolves how many sequences the worker will really be started with.
    /// </summary>
    /// <param name="options">The load options.</param>
    /// <returns>The sequence count.</returns>
    /// <remarks>
    /// <para>
    /// The worker passes every configured count, including one. Automatic (-1) still resolves to
    /// <see cref="DefaultParallelSequences"/> with a unified cache in the upstream server. A
    /// default single-sequence load must not be priced as four recurrent cells: that overestimate
    /// can incorrectly spill a model that fits onto the CPU.
    /// </para>
    /// <para>
    /// Public for the same reason <see cref="ResolveContextLength"/> is: a command that prints the
    /// configuration beside the prediction has to print the value the prediction used, or the two
    /// disagree on screen. <c>rin fit</c> reported <c>parallel 1</c> next to a state sized for four.
    /// </para>
    /// </remarks>
    public static int ResolveSequenceCount(ModelLoadOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);

        return options.ParallelSequences > 0 ? options.ParallelSequences : DefaultParallelSequences;
    }

    /// <summary>
    /// Predicts the transient compute buffers.
    /// </summary>
    /// <param name="model">The inspected model.</param>
    /// <param name="batchSize">The requested logical batch size, or null for the default.</param>
    /// <returns>Buffer size in bytes.</returns>
    /// <remarks>
    /// These scale with the batch being processed rather than with the context being remembered,
    /// which is why a model that loads can still fail on its first long prompt. This is the least
    /// exact of the three terms, and also the smallest.
    /// </remarks>
    public static ulong ComputeBufferBytes(ModelInfo model, int? batchSize)
    {
        ArgumentNullException.ThrowIfNull(model);

        // Asking for a larger logical batch does not enlarge the graph: the physical batch is what
        // is allocated for, and it is capped at llama.cpp's own default.
        var logical = batchSize is { } requested and > 0 ? requested : DefaultPhysicalBatch;
        var physical = (ulong)Math.Min(logical, DefaultPhysicalBatch);

        return checked(
            physical * (ulong)Math.Max(model.EmbeddingLength, 1) * 4 * ActivationTensorsPerToken);
    }

    private static ulong PerLayerBytes(ulong weights, ulong kvCache, int layers) =>
        (weights / (ulong)layers) + (kvCache / (ulong)layers);

    /// <summary>
    /// Distributes layers across devices, filling each before moving to the next.
    /// </summary>
    /// <remarks>
    /// Budgets are kept per device rather than summed. Aggregate VRAM does not imply a fit: two
    /// cards holding 31 GB between them cannot take a 26 GB model if neither can take its share,
    /// which is llama.cpp <see href="https://github.com/ggml-org/llama.cpp/issues/5848">#5848</see>.
    /// Filling in order models llama.cpp's default <c>--split-mode layer</c>, which gives each
    /// device a contiguous slice and keeps layer <c>l</c>'s cache on the device holding layer
    /// <c>l</c>. The compute buffer is charged to the first device that takes a layer, because that
    /// is where the graph is scheduled.
    /// </remarks>
    private static int PlaceLayers(
        ulong weights,
        ulong kvCache,
        ulong compute,
        int layers,
        int requested,
        List<ulong> budgets)
    {
        if (requested == 0 || budgets.Count == 0)
        {
            return 0;
        }

        var perLayer = PerLayerBytes(weights, kvCache, layers);
        if (perLayer == 0)
        {
            return budgets.Any(budget => budget >= compute) ? requested : 0;
        }

        var placed = 0;
        var computeCharged = false;

        foreach (var budget in budgets)
        {
            var available = budget;
            if (!computeCharged)
            {
                if (available <= compute)
                {
                    continue;
                }

                available -= compute;
                if (available < perLayer)
                {
                    continue;
                }

                computeCharged = true;
            }

            placed += (int)Math.Min((ulong)(requested - placed), available / perLayer);
            if (placed >= requested)
            {
                return requested;
            }
        }

        return placed;
    }

    private static List<ulong> DeviceBudgets(
        HardwareProfile hardware,
        IReadOnlyList<string> deviceIds,
        ulong marginBytes)
    {
        var budgets = new List<ulong>();
        foreach (var device in hardware.Devices)
        {
            if (deviceIds.Count > 0 && !deviceIds.Contains(device.Id, StringComparer.OrdinalIgnoreCase))
            {
                continue;
            }

            // Integrated devices are counted like any other. Their free memory is reported by the
            // backend that will do the allocating, not by a system API that folds in WDDM shared
            // memory, so the overcounting behind ollama#8181 and ollama#12342 does not arise here -
            // and excluding them would make every Apple Silicon and APU machine look GPU-less,
            // which is the larger constituency by far.
            var reserved = PerDeviceOverheadBytes + marginBytes;
            budgets.Add(device.FreeMemoryBytes > reserved ? device.FreeMemoryBytes - reserved : 0);
        }

        return budgets;
    }
}
