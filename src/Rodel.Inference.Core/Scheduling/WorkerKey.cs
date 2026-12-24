// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference.Core;

/// <summary>
/// Normalized, immutable worker configuration excluding scheduler-side <see cref="ModelLoadOptions.KeepAlive"/>.
/// </summary>
internal sealed class WorkerConfiguration : IEquatable<WorkerConfiguration>
{
    private readonly string[] _deviceIds;
    private readonly int _hashCode;

    private WorkerConfiguration(
        WorkerPurpose purpose,
        int? contextLength,
        int parallelSequences,
        int? gpuLayers,
        int? batchSize,
        KvCacheType kvCacheType,
        NormalizedSpeculation? speculation,
        NormalizedMoeExpertCache? moeExpertCache,
        ProjectorMode projectorMode,
        string[] deviceIds)
    {
        Purpose = purpose;
        ContextLength = contextLength;
        ParallelSequences = parallelSequences;
        GpuLayers = gpuLayers;
        BatchSize = batchSize;
        KvCacheType = kvCacheType;
        Speculation = speculation;
        MoeExpertCache = moeExpertCache;
        ProjectorMode = projectorMode;
        _deviceIds = deviceIds;
        _hashCode = ComputeHashCode();
    }

    public WorkerPurpose Purpose { get; }

    public int? ContextLength { get; }

    public int ParallelSequences { get; }

    public int? GpuLayers { get; }

    public int? BatchSize { get; }

    public KvCacheType KvCacheType { get; }

    public NormalizedSpeculation? Speculation { get; }

    public NormalizedMoeExpertCache? MoeExpertCache { get; }

    public ProjectorMode ProjectorMode { get; }

    public IReadOnlyList<string> DeviceIds => _deviceIds;

    public static ModelLoadOptions Freeze(ModelLoadOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);

        // Always copy into a fresh private array so caller mutations to an array, List<T>, or a
        // ReadOnlyCollection<T> wrapping a mutable list can never drift ResidentEntry from WorkerKey.
        IReadOnlyList<string> frozenDevices = options.DeviceIds is { Count: > 0 }
            ? Array.AsReadOnly([.. options.DeviceIds])
            : Array.Empty<string>();

        return options with { DeviceIds = frozenDevices };
    }

    public static WorkerConfiguration From(ModelLoadOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);

        var deviceIds = options.DeviceIds is { Count: > 0 }
            ? [.. options.DeviceIds]
            : Array.Empty<string>();

        return new WorkerConfiguration(
            options.Purpose,
            options.ContextLength,
            options.ParallelSequences,
            options.GpuLayers,
            options.BatchSize,
            options.KvCacheType,
            NormalizedSpeculation.From(options.Speculation),
            NormalizedMoeExpertCache.From(options.MoeExpertCache),
            options.ProjectorMode,
            deviceIds);
    }

    public static bool SpeculationEquals(SpeculationOptions? left, SpeculationOptions? right)
        => EqualityComparer<NormalizedSpeculation?>.Default.Equals(
            NormalizedSpeculation.From(left),
            NormalizedSpeculation.From(right));

    public static bool MoeExpertCacheEquals(MoeExpertCacheOptions? left, MoeExpertCacheOptions? right)
        => EqualityComparer<NormalizedMoeExpertCache?>.Default.Equals(
            NormalizedMoeExpertCache.From(left),
            NormalizedMoeExpertCache.From(right));

    public static bool DeviceIdsEqual(IReadOnlyList<string>? left, IReadOnlyList<string>? right)
        => (left ?? []).SequenceEqual(right ?? [], StringComparer.Ordinal);

    public bool Equals(WorkerConfiguration? other)
    {
        if (ReferenceEquals(this, other))
        {
            return true;
        }

        if (other is null || _hashCode != other._hashCode)
        {
            return false;
        }

        return Purpose == other.Purpose
            && ContextLength == other.ContextLength
            && ParallelSequences == other.ParallelSequences
            && GpuLayers == other.GpuLayers
            && BatchSize == other.BatchSize
            && KvCacheType == other.KvCacheType
            && Speculation == other.Speculation
            && MoeExpertCache == other.MoeExpertCache
            && ProjectorMode == other.ProjectorMode
            && _deviceIds.AsSpan().SequenceEqual(other._deviceIds, StringComparer.Ordinal);
    }

    public override bool Equals(object? obj) => obj is WorkerConfiguration other && Equals(other);

    public override int GetHashCode() => _hashCode;

    private int ComputeHashCode()
    {
        var hash = default(HashCode);
        hash.Add(Purpose);
        hash.Add(ContextLength);
        hash.Add(ParallelSequences);
        hash.Add(GpuLayers);
        hash.Add(BatchSize);
        hash.Add(KvCacheType);
        hash.Add(Speculation);
        hash.Add(MoeExpertCache);
        hash.Add(ProjectorMode);
        hash.Add(_deviceIds.Length);
        foreach (var deviceId in _deviceIds)
        {
            hash.Add(deviceId, StringComparer.Ordinal);
        }

        return hash.ToHashCode();
    }

    internal readonly record struct NormalizedSpeculation(
        SpeculativeMode Mode,
        int MaxDraftTokens,
        ModelId? DraftModel,
        int? DraftGpuLayers,
        float DraftMinProbability)
    {
        public static NormalizedSpeculation? From(SpeculationOptions? options)
        {
            if (options is null)
            {
                return null;
            }

            // Reading MaxDraftTokens resolves implicit mode defaults (48 for ngram-simple, 3 for
            // draft modes) so omitted and explicit defaults produce identical worker identity.
            var minProbability = options.DraftMinProbability == 0f ? 0f : options.DraftMinProbability;
            return new NormalizedSpeculation(
                options.Mode,
                options.MaxDraftTokens,
                options.DraftModel,
                options.DraftGpuLayers,
                minProbability);
        }
    }

    internal readonly record struct NormalizedMoeExpertCache(
        int? CacheMiB,
        bool AutoFit,
        int? CpuExpertLayers,
        bool AllCpuExpertLayers,
        float? CpuShare)
    {
        public static NormalizedMoeExpertCache? From(MoeExpertCacheOptions? options)
        {
            if (options is null)
            {
                return null;
            }

            float? cpuShare = options.CpuShare is { } share
                ? (share == 0f ? 0f : share)
                : null;

            return new NormalizedMoeExpertCache(
                options.CacheMiB,
                options.AutoFit,
                options.CpuExpertLayers,
                options.AllCpuExpertLayers,
                cpuShare);
        }
    }
}

/// <summary>
/// Normalized worker identity shared across resident reuse lookup and crash-backoff tracking.
/// </summary>
internal sealed class WorkerKey : IEquatable<WorkerKey>
{
    private readonly int _hashCode;

    private WorkerKey(string runtimeId, ModelId model, WorkerConfiguration configuration)
    {
        RuntimeId = runtimeId;
        Model = model;
        Configuration = configuration;

        var hash = default(HashCode);
        hash.Add(runtimeId, StringComparer.Ordinal);
        hash.Add(model.Name, StringComparer.Ordinal);
        hash.Add(model.Digest, StringComparer.Ordinal);
        hash.Add(configuration);
        _hashCode = hash.ToHashCode();
    }

    public string RuntimeId { get; }

    public ModelId Model { get; }

    public WorkerConfiguration Configuration { get; }

    public static WorkerKey Create(string runtimeId, ModelId model, ModelLoadOptions options)
    {
        ArgumentNullException.ThrowIfNull(runtimeId);
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(options);

        return new WorkerKey(runtimeId, model, WorkerConfiguration.From(options));
    }

    public bool Equals(WorkerKey? other)
    {
        if (ReferenceEquals(this, other))
        {
            return true;
        }

        if (other is null || _hashCode != other._hashCode)
        {
            return false;
        }

        return string.Equals(RuntimeId, other.RuntimeId, StringComparison.Ordinal)
            && string.Equals(Model.Name, other.Model.Name, StringComparison.Ordinal)
            && string.Equals(Model.Digest, other.Model.Digest, StringComparison.Ordinal)
            && Configuration.Equals(other.Configuration);
    }

    public override bool Equals(object? obj) => obj is WorkerKey other && Equals(other);

    public override int GetHashCode() => _hashCode;
}
