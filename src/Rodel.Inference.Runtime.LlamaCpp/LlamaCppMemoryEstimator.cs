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

        var context = ResolveContextLength(model, options);

        var weights = model.FileSizeBytes;
        var kvCache = KvCacheBytes(model, options, context);
        var compute = ComputeBufferBytes(model, options.BatchSize);
        var total = checked(weights + kvCache + compute);

        var layers = Math.Max(model.BlockCount, 1);
        var budgets = DeviceBudgets(hardware, options.DeviceIds, marginBytes);
        var requested = Math.Clamp(options.GpuLayers ?? layers, 0, layers);

        var placed = PlaceLayers(weights, kvCache, compute, layers, requested, budgets);

        // A per-layer share is a division and loses a remainder. When every layer is placed, charge
        // the exact total instead, so a full offload never reports a spill of bytes that are only an
        // artefact of the rounding.
        var perLayer = PerLayerBytes(weights, kvCache, layers);
        var deviceBytes = placed switch
        {
            0 => 0UL,
            _ when placed == layers => total,
            _ => (perLayer * (ulong)placed) + compute,
        };

        return new MemoryEstimate(
            weights,
            kvCache,
            compute,
            deviceBytes,
            total - Math.Min(deviceBytes, total),
            placed);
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
    /// Predicts the key/value cache.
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
    /// </para>
    /// <para>
    /// Verified against a real load of Qwen3-0.6B-Q4_0 at 40960 tokens, which reports
    /// <c>llama_kv_cache: size = 4480.00 MiB (40960 cells, 28 layers, 1/1 seqs)</c> and is what this
    /// returns to the byte.
    /// </para>
    /// </remarks>
    public static ulong KvCacheBytes(ModelInfo model, ModelLoadOptions options, int context)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(options);

        var perToken = checked(
            ((ulong)Math.Max(model.KeyLength, 0) + (ulong)Math.Max(model.ValueLength, 0))
            * (ulong)Math.Max(model.HeadCountKv, 0)
            * (ulong)Math.Max(model.BlockCount, 0));

        // Quantized caches are packed in 32-element blocks carrying a 16-bit scale, so the cost per
        // element is the quantized width plus the amortised scale, not the width alone.
        var numerator = options.KvCacheType switch
        {
            KvCacheType.Q8_0 => 34UL,
            KvCacheType.Q4_0 => 18UL,
            _ => 64UL,
        };

        return checked(perToken * (ulong)Math.Max(context, 0) * numerator / 32);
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
            return requested;
        }

        var placed = 0;
        var first = true;

        foreach (var budget in budgets)
        {
            var available = budget;
            if (first)
            {
                available = available > compute ? available - compute : 0;
                first = false;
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
