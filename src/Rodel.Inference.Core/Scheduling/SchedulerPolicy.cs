// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Globalization;

namespace Rodel.Inference.Core;

/// <summary>
/// Decides what happens to a request: reuse, load, evict first, or wait.
/// </summary>
/// <remarks>
/// <para>
/// Pure and synchronous by design. Every scheduling defect worth catching is a decision defect —
/// the wrong victim, an interrupted request, a reload that should have been a reuse — and none of
/// them need a process, a device or a clock to reproduce. Keeping the decision separate from its
/// execution is also what upstream's own tests fall back to: ollama's channel loop is tested with
/// six `time.Sleep` calls, while its decision functions are called directly and are deterministic.
/// </para>
/// <para>
/// The policy never sums resident models into a budget. A freshly probed
/// <see cref="HardwareProfile"/> already reports free memory net of everything loaded, including
/// consumers this host did not start. A resident's measured footprint is used for one thing only:
/// how much unloading it would give back.
/// </para>
/// </remarks>
public static class SchedulerPolicy
{
    /// <summary>
    /// Orders resident models from most to least evictable.
    /// </summary>
    /// <param name="residents">The models to order.</param>
    /// <returns>Idle models with a known device footprint only, most evictable first.</returns>
    /// <remarks>
    /// <para>
    /// Busy models are excluded rather than ranked last. Ranking them last still allows one to be
    /// chosen when nothing else is available, which is precisely the llama.cpp router behaviour its
    /// users reported twice as a bug
    /// (<see href="https://github.com/ggml-org/llama.cpp/issues/21678">#21678</see>,
    /// <see href="https://github.com/ggml-org/llama.cpp/pull/23640">#23640</see>).
    /// </para>
    /// <para>
    /// Models whose device footprint is unknown are excluded for a second reason: automatic
    /// eviction exists only to free the memory a new load needs, and a resident credited with no
    /// measured device bytes cannot be shown to free any. The ONNX Runtime backend produces this
    /// state whenever NVML is unavailable — it can name the model it is holding but not how much of
    /// the device that costs — and unloading it on a guess interrupts a working model to make room
    /// that may not appear. Such a resident is still expired by keep-alive and removed by an
    /// explicit unload; it is only kept out of the <em>automatic</em> victim set.
    /// </para>
    /// <para>
    /// Keep-alive comes before recency because it is the only thing the caller said out loud. A
    /// model asked to stay for a day should outlive one that took the five-minute default, however
    /// recently the latter was used. Recency then separates equals, and the model identifier
    /// separates the rest: without a final total-ordering key the victim depends on enumeration
    /// order, which is ollama
    /// <see href="https://github.com/ollama/ollama/pull/10185">#10185</see>.
    /// </para>
    /// </remarks>
    public static IReadOnlyList<ResidentModel> OrderForEviction(IReadOnlyList<ResidentModel> residents)
    {
        ArgumentNullException.ThrowIfNull(residents);

        return [.. residents
            .Where(resident => !resident.IsBusy && resident.DeviceMemoryKnown)
            .OrderBy(resident => EvictionRank(resident.LoadOptions.KeepAlive))
            .ThenBy(resident => resident.LastUsed)
            .ThenBy(resident => resident.Model.ToString(), StringComparer.Ordinal)];
    }

    /// <summary>
    /// Decides whether a loaded worker can serve a request without being restarted.
    /// </summary>
    /// <param name="resident">Options the worker was started with.</param>
    /// <param name="requested">Options the request asks for.</param>
    /// <param name="reason">The first setting that differs, when reuse is refused.</param>
    /// <returns><see langword="true"/> when the worker can serve the request as it stands.</returns>
    /// <remarks>
    /// <para>
    /// Compared field by field rather than with record equality, for two reasons. Record equality
    /// compares <see cref="ModelLoadOptions.DeviceIds"/> by reference, so two independently built
    /// option sets naming the same devices would compare unequal and silently force a reload. And
    /// record equality would include <see cref="ModelLoadOptions.KeepAlive"/>, which no worker ever
    /// sees: it is how long the scheduler holds the worker, not how the worker was built. Including
    /// it would tear down and relaunch a model because a second caller asked to keep it for longer,
    /// which is the failure in ollama
    /// <see href="https://github.com/ollama/ollama/issues/8903">#8903</see>.
    /// </para>
    /// <para>
    /// The refusal reason is an output rather than a log line because a reload the caller did not
    /// ask for is otherwise invisible.
    /// </para>
    /// </remarks>
    public static bool CanReuse(ModelLoadOptions resident, ModelLoadOptions requested, out string reason)
    {
        ArgumentNullException.ThrowIfNull(resident);
        ArgumentNullException.ThrowIfNull(requested);

        if (resident.Purpose != requested.Purpose)
        {
            reason = Differs("purpose", resident.Purpose, requested.Purpose);
            return false;
        }

        if (resident.ContextLength != requested.ContextLength)
        {
            reason = Differs("context length", resident.ContextLength, requested.ContextLength);
            return false;
        }

        if (resident.ParallelSequences != requested.ParallelSequences)
        {
            reason = Differs("parallel sequences", resident.ParallelSequences, requested.ParallelSequences);
            return false;
        }

        if (resident.GpuLayers != requested.GpuLayers)
        {
            reason = Differs("gpu layers", resident.GpuLayers, requested.GpuLayers);
            return false;
        }

        if (resident.BatchSize != requested.BatchSize)
        {
            reason = Differs("batch size", resident.BatchSize, requested.BatchSize);
            return false;
        }

        if (resident.KvCacheType != requested.KvCacheType)
        {
            reason = Differs("kv cache type", resident.KvCacheType, requested.KvCacheType);
            return false;
        }

        if (!WorkerConfiguration.SpeculationEquals(resident.Speculation, requested.Speculation))
        {
            reason = Differs("speculative decoding", resident.Speculation, requested.Speculation);
            return false;
        }

        if (!WorkerConfiguration.MoeExpertCacheEquals(resident.MoeExpertCache, requested.MoeExpertCache))
        {
            reason = Differs("MoE expert cache", resident.MoeExpertCache, requested.MoeExpertCache);
            return false;
        }

        if (resident.ProjectorMode != requested.ProjectorMode)
        {
            reason = Differs("projector mode", resident.ProjectorMode, requested.ProjectorMode);
            return false;
        }

        if (!WorkerConfiguration.DeviceIdsEqual(resident.DeviceIds, requested.DeviceIds))
        {
            reason = Differs(
                "devices",
                string.Join(',', resident.DeviceIds ?? []),
                string.Join(',', requested.DeviceIds ?? []));
            return false;
        }

        reason = string.Empty;
        return true;
    }

    /// <summary>
    /// Plans a request against a snapshot of the machine.
    /// </summary>
    /// <param name="runtime">The backend that prices a configuration.</param>
    /// <param name="snapshot">Freshly probed hardware and the models currently held.</param>
    /// <param name="model">Identity of the model being requested.</param>
    /// <param name="info">The inspected model.</param>
    /// <param name="options">The load options asked for.</param>
    /// <returns>The plan.</returns>
    public static AdmissionPlan Decide(
        IInferenceRuntime runtime,
        SchedulerSnapshot snapshot,
        ModelId model,
        ModelInfo info,
        ModelLoadOptions options)
    {
        ArgumentNullException.ThrowIfNull(runtime);
        ArgumentNullException.ThrowIfNull(snapshot);
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(info);
        ArgumentNullException.ThrowIfNull(options);

        if (FindReusable(snapshot.Residents, runtime.Id, model, options) is { } reusable)
        {
            return new AdmissionPlan(
                AdmissionOutcome.Reuse,
                reusable,
                [],
                FitsAfterPlan: true,
                $"'{model.Name}' is already loaded with these options.");
        }

        MemoryEstimate estimate;
        try { estimate = runtime.EstimateMemory(info, options, snapshot.Hardware); }
        catch (ArgumentException invalid)
        {
            throw new ModelLoadException(new InferenceError(InferenceErrorKind.InvalidRequest, invalid.Message), invalid);
        }

        // An incomplete estimate is a floor, not a footprint: a term the backend could not price is
        // reported as zero (the ONNX Runtime GenAI compute allocation, unknown until measured). Its
        // total is known to be too low, so it must not decide a fit or justify an eviction. This is
        // the same honest attempt the null-hardware path makes — the worker is the authority on what
        // it can place — rather than acting on a number that cannot be trusted.
        if (!estimate.IsComplete || !estimate.IsPlacementKnown)
        {
            return new AdmissionPlan(
                AdmissionOutcome.Load,
                Reusable: null,
                [],
                FitsAfterPlan: false,
                $"'{model.Name}' is being loaded without a complete memory plan: the backend cannot "
                    + "predict its full footprint, so nothing is evicted and the worker places what it can.");
        }

        if (estimate.FitsFullyOnDevices)
        {
            return new AdmissionPlan(
                AdmissionOutcome.Load,
                Reusable: null,
                [],
                FitsAfterPlan: true,
                $"'{model.Name}' fits in the memory that is free.");
        }

        // Eviction is only worth doing when it changes the answer. Accumulate per-device memory
        // credits incrementally across ordered candidates instead of rebuilding victim prefixes.
        var candidates = OrderForEviction(snapshot.Residents);
        Dictionary<string, ulong>? credits = null;
        for (var index = 0; index < candidates.Count; index++)
        {
            credits ??= new Dictionary<string, ulong>(StringComparer.Ordinal);
            AddCredits(credits, candidates[index]);

            var freed = runtime.EstimateMemory(info, options, ApplyCredits(snapshot.Hardware, credits));
            if (!freed.FitsFullyOnDevices)
            {
                continue;
            }

            var count = index + 1;
            var victims = new ResidentModel[count];
            for (var victimIndex = 0; victimIndex < count; victimIndex++)
            {
                victims[victimIndex] = candidates[victimIndex];
            }

            var names = string.Join(", ", victims.Select(victim => $"'{victim.Model.Name}'"));
            return new AdmissionPlan(
                AdmissionOutcome.Evict,
                Reusable: null,
                victims,
                FitsAfterPlan: true,
                $"'{model.Name}' fits once {names} {(count == 1 ? "is" : "are")} unloaded.");
        }

        // Nothing idle is enough. If the busy models hold what is missing, the memory exists and
        // the only thing wrong is the timing, so wait for them instead of interrupting them.
        var hasBusy = false;
        foreach (var resident in snapshot.Residents)
        {
            if (!resident.IsBusy)
            {
                continue;
            }

            hasBusy = true;
            credits ??= new Dictionary<string, ulong>(StringComparer.Ordinal);
            AddCredits(credits, resident);
        }

        if (hasBusy)
        {
            var everything = ApplyCredits(snapshot.Hardware, credits!);
            if (runtime.EstimateMemory(info, options, everything).FitsFullyOnDevices)
            {
                return new AdmissionPlan(
                    AdmissionOutcome.Wait,
                    Reusable: null,
                    [],
                    FitsAfterPlan: true,
                    $"'{model.Name}' needs memory held by a model that is still answering; waiting for it.");
            }
        }

        return new AdmissionPlan(
            AdmissionOutcome.Load,
            Reusable: null,
            [],
            FitsAfterPlan: false,
            $"'{model.Name}' does not fit on this machine even with everything else unloaded; "
                + "loading anyway and letting the worker place what it can.");
    }

    /// <summary>
    /// Accumulates a resident's per-device memory into <paramref name="credits"/>.
    /// </summary>
    /// <remarks>
    /// Free memory is credited per device, never pooled. Two cards holding 31 GB between them do
    /// not take a 26 GB model if either one is too small — llama.cpp
    /// <see href="https://github.com/ggml-org/llama.cpp/issues/5848">#5848</see>.
    /// </remarks>
    private static void AddCredits(Dictionary<string, ulong> credits, ResidentModel victim)
    {
        foreach (var (device, bytes) in victim.DeviceMemoryBytes)
        {
            credits[device] = credits.TryGetValue(device, out var running)
                ? SaturatingAdd(running, bytes)
                : bytes;
        }
    }

    /// <summary>
    /// Produces the hardware profile that would exist if the accumulated per-device credits were freed.
    /// </summary>
    private static HardwareProfile ApplyCredits(HardwareProfile hardware, Dictionary<string, ulong> credits)
    {
        var devices = new List<DeviceInfo>(hardware.Devices.Count);
        foreach (var device in hardware.Devices)
        {
            var free = credits.TryGetValue(device.Id, out var credit)
                ? Math.Min(device.TotalMemoryBytes, SaturatingAdd(device.FreeMemoryBytes, credit))
                : device.FreeMemoryBytes;

            devices.Add(device with { FreeMemoryBytes = free });
        }

        return hardware with { Devices = devices };
    }

    private static ulong SaturatingAdd(ulong left, ulong right)
        => ulong.MaxValue - left < right ? ulong.MaxValue : left + right;

    private static ResidentModel? FindReusable(
        IReadOnlyList<ResidentModel> residents,
        string runtimeId,
        ModelId model,
        ModelLoadOptions options)
    {
        foreach (var resident in residents)
        {
            if ((resident.Backend.Length == 0 || string.Equals(resident.Backend, runtimeId, StringComparison.Ordinal))
                && resident.Model == model
                && CanReuse(resident.LoadOptions, options, out _))
            {
                return resident;
            }
        }

        return null;
    }

    /// <summary>
    /// Maps a keep-alive to a sort key where "keep until evicted" ranks as the most protected.
    /// </summary>
    /// <remarks>
    /// A negative keep-alive means the caller pinned the model, so it must sort behind every finite
    /// duration rather than in front of them. ollama arrives at the same ordering by casting the
    /// duration to an unsigned integer and letting it wrap, which works and reads as an accident.
    /// </remarks>
    private static TimeSpan EvictionRank(TimeSpan keepAlive)
        => keepAlive < TimeSpan.Zero ? TimeSpan.MaxValue : keepAlive;

    private static string Differs<T>(string setting, T resident, T requested)
        => string.Format(
            CultureInfo.InvariantCulture,
            "{0} differs: loaded with {1}, requested {2}",
            setting,
            Describe(resident),
            Describe(requested));

    private static string Describe<T>(T value) => value switch
    {
        null => "default",
        string text when text.Length == 0 => "any",
        _ => string.Format(CultureInfo.InvariantCulture, "{0}", value),
    };
}
