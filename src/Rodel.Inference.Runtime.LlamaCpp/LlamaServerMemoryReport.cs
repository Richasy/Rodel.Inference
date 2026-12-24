// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Globalization;
using System.Text.RegularExpressions;

namespace Rodel.Inference.Runtime.LlamaCpp;

/// <summary>
/// Accumulates what a worker reports about the memory it actually allocated.
/// </summary>
/// <remarks>
/// <para>
/// The estimate this project computes before a load is a prediction; this is the measurement that
/// corrects it. `llama-server` announces every buffer it allocates, per device, as it loads, which
/// is ground truth available for the cost of reading a stream this host already drains.
/// </para>
/// <para>
/// The lines are only emitted at log verbosity 4, which is why the worker is launched with it. Their
/// shapes come from `llama.cpp/src`, for example
/// <c>"%s: %10s KV buffer size = %8.2f MiB\n"</c>, and are matched without anchoring to the start of
/// a line so that a log prefix or timestamp cannot silently break parsing.
/// </para>
/// <para>
/// Instances are safe for concurrent use: a worker's two output streams are drained by separate
/// tasks, and the scheduler reads the totals while they are still arriving.
/// </para>
/// </remarks>
public sealed partial class LlamaServerMemoryReport
{
    private readonly Lock _gate = new();
    private readonly Dictionary<BufferKey, ulong> _buffers = [];
    private readonly Dictionary<string, ulong> _freeAtLoad = new(StringComparer.Ordinal);
    private string _cache = string.Empty;
    private string _owner = "target";
    private readonly TaskCompletionSource<bool> _moeAllocation = new(TaskCreationOptions.RunContinuationsAsynchronously);
    private bool _moeFitKeptAllOnDevice;
    internal bool ExpectMoeCache { get; init; }
    internal bool AllowZeroMoeCacheWhenFits { get; init; }
    internal IReadOnlyDictionary<string, string>? DeviceIdMap { get; init; }

    /// <summary>Identifies one allocation, so a later report of it replaces the earlier one.</summary>
    /// <remarks>
    /// <para>
    /// The parameter-fitting pass allocates nothing but announces the same buffers with different
    /// values before the real load. Keying by what the buffer <em>is</em>, and letting the last
    /// report win, leaves the final numbers rather than the sum of every attempt.
    /// </para>
    /// <para>
    /// <b><see cref="Cache"/> is why a sliding-window model is measured correctly.</b> Such a model
    /// allocates <em>two</em> KV caches and the worker announces both under an identical prefix —
    /// <c>llama_kv_cache: CUDA0 KV buffer size = 512.00 MiB</c> then
    /// <c>= 1440.00 MiB</c> — so without this field the first is silently overwritten and the
    /// measured total loses a whole cache. That is ollama
    /// <see href="https://github.com/ollama/ollama/issues/17037">#17037</see>, where <c>ollama ps</c>
    /// under-reports a gemma3 load by 2.4 GiB at 128k. ollama detects pass boundaries to decide
    /// when to sum; llama.cpp names each cache on the line before
    /// (<c>llama_kv_cache_iswa: creating {non-SWA,SWA} KV cache</c>), so the name is a key and
    /// last-writer-wins keeps working unchanged.
    /// </para>
    /// </remarks>
    private readonly record struct BufferKey(string Component, string Backend, string Kind, string Cache, string Owner);

    internal async Task VerifyMoeCacheAsync(CancellationToken cancellationToken)
    {
        if (!await _moeAllocation.Task.WaitAsync(cancellationToken).ConfigureAwait(false))
            throw new InvalidOperationException("The worker did not allocate a nonzero MoE expert cache. Check the cache budget, CPU expert placement and backend support.");
    }

    /// <summary>How many layers the worker placed on accelerators.</summary>
    /// <remarks>
    /// Compared against the model's block count this is off by one: llama.cpp counts the output
    /// layer, so a 28-block model reports <c>29/29</c>. Both numbers are kept rather than reconciled,
    /// because the pair is what the worker said.
    /// </remarks>
    public int OffloadedLayers
    {
        get
        {
            lock (_gate)
            {
                return field;
            }
        }

        private set;
    }

    /// <summary>How many layers the worker counted in total.</summary>
    public int TotalLayers
    {
        get
        {
            lock (_gate)
            {
                return field;
            }
        }

        private set;
    }

    /// <summary>Whether anything has been observed yet.</summary>
    public bool HasMeasurements
    {
        get
        {
            lock (_gate)
            {
                return _buffers.Count > 0;
            }
        }
    }

    /// <summary>
    /// Reads one line of worker output.
    /// </summary>
    /// <param name="line">A line from the worker's stdout or stderr.</param>
    public void Observe(string line)
    {
        ArgumentNullException.ThrowIfNull(line);

        if (line.Contains("loading draft model", StringComparison.Ordinal)
            || line.Contains("creating MTP draft context", StringComparison.Ordinal))
        {
            lock (_gate) { _owner = "draft"; _cache = string.Empty; }
        }

        if (MoeLine().Match(line) is { Success: true } moe)
        {
            if (TryParseMibToBytes(moe.Groups["mib"].ValueSpan, out var bytes))
            {
                lock (_gate)
                {
                    _buffers[new BufferKey("moe_cache", moe.Groups["backend"].Value, "MoE", string.Empty, _owner)] = bytes;
                }
            }

            return;
        }

        if (ExpectMoeCache && AllowZeroMoeCacheWhenFits
            && line.Contains("no experts are kept in the CPU", StringComparison.Ordinal))
        {
            lock (_gate)
            {
                _moeFitKeptAllOnDevice = true;
            }
        }

        if (ExpectMoeCache && (line.Contains("constructing llama_context", StringComparison.Ordinal)
            || line.Contains("MoE cache is disabled", StringComparison.Ordinal)))
        {
            lock (_gate)
            {
                foreach (var key in _buffers.Keys.Where(key => key.Kind == "MoE" && key.Owner == _owner).ToArray()) _buffers.Remove(key);
            }
        }

        if (ExpectMoeCache && line.Contains("listening on http", StringComparison.Ordinal))
        {
            lock (_gate)
            {
                var allocated = _buffers.Any(entry => entry.Key.Kind == "MoE" && entry.Key.Owner == "target" && entry.Value > 0);
                _moeAllocation.TrySetResult(allocated || (AllowZeroMoeCacheWhenFits && _moeFitKeptAllOnDevice));
            }
        }

        // Read before the buffer line, because it names the cache the next buffer belongs to.
        if (CacheLine().Match(line) is { Success: true } cache)
        {
            lock (_gate)
            {
                _cache = cache.Groups["name"].Value.Trim();
            }

            return;
        }

        if (BufferLine().Match(line) is { Success: true } buffer)
        {
            if (TryParseMibToBytes(buffer.Groups["mib"].ValueSpan, out var bytes))
            {
                var kind = buffer.Groups["kind"].Value;

                lock (_gate)
                {
                    // Only a KV buffer needs the discriminator: it is the only kind a model allocates
                    // more than one of on the same device under the same component name.
                    var key = new BufferKey(
                        buffer.Groups["component"].Value,
                        buffer.Groups["backend"].Value,
                        kind,
                        kind is "KV" ? _cache : string.Empty,
                        _owner);

                    _buffers[key] = bytes;
                }
            }

            return;
        }

        if (DeviceLine().Match(line) is { Success: true } device)
        {
            if (TryParseWholeMibToBytes(device.Groups["mib"].ValueSpan, out var freeBytes))
            {
                lock (_gate)
                {
                    if (_owner == "target")
                    {
                        _freeAtLoad[device.Groups["id"].Value] = freeBytes;
                    }
                }
            }

            return;
        }

        if (OffloadLine().Match(line) is { Success: true } offload)
        {
            if (int.TryParse(offload.Groups["placed"].ValueSpan, NumberStyles.None, CultureInfo.InvariantCulture, out var placed)
                && int.TryParse(offload.Groups["total"].ValueSpan, NumberStyles.None, CultureInfo.InvariantCulture, out var total))
            {
                lock (_gate)
                {
                    if (_owner == "target")
                    {
                        OffloadedLayers = placed;
                        TotalLayers = total;
                    }
                }
            }
        }
    }

    /// <summary>
    /// Totals the device memory the worker allocated, per device.
    /// </summary>
    /// <returns>Bytes per device identifier, for accelerator memory only.</returns>
    public IReadOnlyDictionary<string, ulong> DeviceMemoryBytes()
    {
        var totals = new Dictionary<string, ulong>(StringComparer.Ordinal);

        lock (_gate)
        {
            foreach (var (key, bytes) in _buffers)
            {
                if (!IsDeviceBuffer(key.Backend))
                {
                    continue;
                }

                var device = RemapDevice(DeviceOf(key.Backend));
                totals[device] = totals.GetValueOrDefault(device) + bytes;
            }
        }

        return totals;
    }

    /// <summary>Totals the memory the worker allocated in host memory.</summary>
    /// <returns>Bytes.</returns>
    public ulong HostMemoryBytes()
    {
        var total = 0UL;

        lock (_gate)
        {
            foreach (var (key, bytes) in _buffers)
            {
                if (!IsDeviceBuffer(key.Backend))
                {
                    total += bytes;
                }
            }
        }

        return total;
    }

    /// <summary>Free device memory as the worker saw it at load time, per device.</summary>
    /// <returns>Bytes per device identifier.</returns>
    /// <remarks>
    /// Worth keeping separately from a live probe: this is what the worker actually had to work
    /// with, so a load that behaved unexpectedly can be explained without re-reading a machine whose
    /// state has since moved on.
    /// </remarks>
    public IReadOnlyDictionary<string, ulong> FreeAtLoadBytes()
    {
        var result = new Dictionary<string, ulong>(StringComparer.Ordinal);

        lock (_gate)
        {
            foreach (var (device, bytes) in _freeAtLoad)
            {
                result[RemapDevice(device)] = bytes;
            }
        }

        return result;
    }

    private string RemapDevice(string device) =>
        DeviceIdMap is not null && DeviceIdMap.TryGetValue(device, out var mapped)
            ? mapped
            : device;

    private static bool TryParseMibToBytes(ReadOnlySpan<char> value, out ulong bytes)
    {
        bytes = 0;
        if (!double.TryParse(value, NumberStyles.AllowDecimalPoint, CultureInfo.InvariantCulture, out var mib)
            || !double.IsFinite(mib)
            || mib < 0)
        {
            return false;
        }

        var scaled = mib * (1024.0 * 1024.0);
        if (!double.IsFinite(scaled) || scaled >= ulong.MaxValue)
        {
            return false;
        }

        bytes = (ulong)scaled;
        return true;
    }

    private static bool TryParseWholeMibToBytes(ReadOnlySpan<char> value, out ulong bytes)
    {
        const ulong BytesPerMib = 1024UL * 1024UL;
        bytes = 0;

        if (!ulong.TryParse(value, NumberStyles.None, CultureInfo.InvariantCulture, out var mib)
            || mib > ulong.MaxValue / BytesPerMib)
        {
            return false;
        }

        bytes = mib * BytesPerMib;
        return true;
    }

    /// <summary>
    /// Decides whether a buffer's backend name denotes accelerator memory.
    /// </summary>
    /// <param name="backend">The backend name the worker printed, such as <c>CUDA0</c>.</param>
    /// <returns>True when the buffer occupies device memory.</returns>
    /// <remarks>
    /// The distinction is not obvious from the names. <c>CPU_Mapped</c> is host memory holding
    /// memory-mapped weights, while <c>MTL0_Mapped</c> is device memory doing the same job; and a
    /// <c>*_Host</c> buffer is host memory pinned by a device backend, so <c>CUDA_Host</c> is not
    /// VRAM despite the prefix.
    /// </remarks>
    public static bool IsDeviceBuffer(string backend)
    {
        ArgumentNullException.ThrowIfNull(backend);

        if (backend is "CPU" or "BLAS" || backend.StartsWith("CPU_", StringComparison.Ordinal))
        {
            return false;
        }

        return !backend.EndsWith("_Host", StringComparison.Ordinal);
    }

    /// <summary>
    /// Reduces a buffer's backend name to the device that owns it.
    /// </summary>
    /// <param name="backend">The backend name the worker printed.</param>
    /// <returns>The device identifier.</returns>
    /// <remarks>
    /// A single device reports buffers under several names, so <c>CUDA0_Mapped</c> has to be totalled
    /// against the same device as <c>CUDA0</c> rather than counted as a second one.
    /// </remarks>
    public static string DeviceOf(string backend)
    {
        ArgumentNullException.ThrowIfNull(backend);

        foreach (var suffix in (ReadOnlySpan<string>)["_Mapped", "_REPACK", "_Private"])
        {
            if (backend.EndsWith(suffix, StringComparison.Ordinal))
            {
                return backend[..^suffix.Length];
            }
        }

        return backend;
    }

    // "load_tensors:        CUDA0 model buffer size =   319.96 MiB"
    // "llama_kv_cache:      CUDA0 KV buffer size =   448.00 MiB"
    // "sched_reserve:  CUDA_Host compute buffer size =     8.01 MiB"
    [GeneratedRegex(
        @"(?<component>[A-Za-z_][A-Za-z0-9_]*):\s+(?<backend>\S+)\s+(?<kind>model|KV|compute|output|RS)\s+buffer size\s*=\s*(?<mib>[\d.]+)\s*MiB",
        RegexOptions.ExplicitCapture)]
    private static partial Regex BufferLine();

    [GeneratedRegex(@"(?<backend>\S+)\s+MoE cache size\s*=\s*(?<mib>[\d.]+)\s*MiB", RegexOptions.ExplicitCapture)]
    private static partial Regex MoeLine();

    // "llama_kv_cache_iswa: creating non-SWA KV cache, size = 32768 cells"
    // "llama_kv_cache_iswa: creating     SWA KV cache, size =  4608 cells"
    // "llama_kv_cache_dsa:  creating main KV cache, size = ... cells"
    [GeneratedRegex(
        @"creating\s+(?<name>.+?)\s+KV cache, size\s*=\s*\d+\s+cells",
        RegexOptions.ExplicitCapture)]
    private static partial Regex CacheLine();

    // "llama_prepare_model_devices: using device CUDA0 (NVIDIA GeForce RTX 4090) (0000:01:00.0) - 23036 MiB free"
    [GeneratedRegex(
        @"using device (?<id>\S+)\s+\(.*\)\s+-\s+(?<mib>\d+)\s+MiB free",
        RegexOptions.ExplicitCapture)]
    private static partial Regex DeviceLine();

    // "load_tensors: offloaded 29/29 layers to GPU"
    [GeneratedRegex(
        @"offloaded\s+(?<placed>\d+)/(?<total>\d+)\s+layers to GPU",
        RegexOptions.ExplicitCapture)]
    private static partial Regex OffloadLine();
}
