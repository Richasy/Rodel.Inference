// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference.Core;

/// <summary>
/// Immutable internal identifier for a resident worker entry, independent of public
/// <see cref="ResidentModel"/> snapshots whose <see cref="ModelLoadOptions.KeepAlive"/> can change.
/// </summary>
internal readonly record struct ResidentEntryId(long Value);

/// <summary>
/// Mutable scheduler bookkeeping for a single resident worker process.
/// All mutable fields are accessed strictly under the scheduler's synchronization lock.
/// </summary>
internal sealed class ResidentEntry(
    ResidentEntryId id,
    IInferenceWorker worker,
    WorkerKey key,
    ModelLoadOptions loadOptions,
    IReadOnlyDictionary<string, ulong> deviceMemoryBytes,
    bool deviceMemoryKnown,
    DateTimeOffset loadedAt)
{
    private ITimer? _expiry;
    private TaskCompletionSource? _drained;

    public ResidentEntryId Id { get; } = id;

    public IInferenceWorker Worker { get; } = worker;

    public WorkerKey Key { get; } = key;

    public string RuntimeId => Key.RuntimeId;

    public ModelId Model => Key.Model;

    public ModelLoadOptions LoadOptions { get; } = WorkerConfiguration.Freeze(loadOptions);

    public IReadOnlyDictionary<string, ulong> DeviceMemoryBytes { get; } = deviceMemoryBytes;

    public bool DeviceMemoryKnown { get; } = deviceMemoryKnown;

    public int Leases { get; set; }

    public DateTimeOffset LastUsed { get; set; } = loadedAt;

    public TimeSpan KeepAlive { get; set; } = loadOptions.KeepAlive;

    public long ExpiryGeneration { get; private set; }

    public DateTimeOffset ExpiresAt { get; set; }

    public ResidentModel ToResident()
        => new(Model, LoadOptions with { KeepAlive = KeepAlive }, DeviceMemoryBytes, Leases, LastUsed, DeviceMemoryKnown)
        {
            Backend = RuntimeId,
        };

    public ITimer? TakeLease()
    {
        Leases++;
        return InvalidateExpiry();
    }

    public long NextExpiryGeneration() => ++ExpiryGeneration;

    public void SetExpiryTimer(ITimer timer)
    {
        _expiry = timer;
    }

    public ITimer? InvalidateExpiry()
    {
        ExpiryGeneration++;
        var timer = _expiry;
        _expiry = null;
        return timer;
    }

    public Task GetDrainedTask()
    {
        if (Leases <= 0)
        {
            return Task.CompletedTask;
        }

        _drained ??= new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        return _drained.Task;
    }

    public TaskCompletionSource? DetachDrained()
    {
        var drained = _drained;
        _drained = null;
        return drained;
    }
}

/// <summary>
/// Active resident table keyed by immutable <see cref="ResidentEntryId"/>.
/// All operations require the caller to hold the scheduler's synchronization lock.
/// </summary>
internal sealed class ResidentRegistry
{
    private readonly Dictionary<ResidentEntryId, ResidentEntry> _entries = [];
    private long _nextId;

    public ResidentEntry Add(
        IInferenceWorker worker,
        WorkerKey key,
        ModelLoadOptions loadOptions,
        IReadOnlyDictionary<string, ulong> deviceMemoryBytes,
        bool deviceMemoryKnown,
        DateTimeOffset loadedAt)
    {
        var id = new ResidentEntryId(++_nextId);
        var entry = new ResidentEntry(
            id,
            worker,
            key,
            loadOptions,
            deviceMemoryBytes,
            deviceMemoryKnown,
            loadedAt);

        _entries.Add(id, entry);
        return entry;
    }

    public bool Contains(ResidentEntryId id) => _entries.ContainsKey(id);

    public bool TryGet(ResidentEntryId id, out ResidentEntry entry) => _entries.TryGetValue(id, out entry!);

    public bool Remove(ResidentEntryId id) => _entries.Remove(id);

    public ResidentEntry? FindHealthyReusable(WorkerKey key)
    {
        foreach (var entry in _entries.Values)
        {
            if (entry.Key.Equals(key) && entry.Worker.IsHealthy)
            {
                return entry;
            }
        }

        return null;
    }

    public List<ResidentEntry> RemoveMatching(ModelId model)
    {
        var removed = new List<ResidentEntry>();
        foreach (var entry in _entries.Values)
        {
            if (MatchesForUnload(entry.Model, model))
            {
                removed.Add(entry);
            }
        }

        foreach (var entry in removed)
        {
            _entries.Remove(entry.Id);
        }

        return removed;
    }

    private static bool MatchesForUnload(ModelId resident, ModelId target)
    {
        if (!ArtifactIdentity.ModelNamesMatch(resident.Name, target.Name))
        {
            return false;
        }

        if (target.Digest is null)
        {
            return true;
        }

        if (resident.Digest is null)
        {
            return false;
        }

        if (ArtifactIdentity.TryCanonicalizeDigest(resident.Digest, out var residentDigest)
            && ArtifactIdentity.TryCanonicalizeDigest(target.Digest, out var targetDigest))
        {
            return string.Equals(residentDigest, targetDigest, StringComparison.Ordinal);
        }

        return string.Equals(resident.Digest, target.Digest, StringComparison.Ordinal);
    }

    public List<ResidentEntry> RemoveIdleUnhealthy()
    {
        var dead = new List<ResidentEntry>();
        foreach (var entry in _entries.Values)
        {
            if (entry.Leases <= 0 && !entry.Worker.IsHealthy)
            {
                dead.Add(entry);
            }
        }

        foreach (var entry in dead)
        {
            _entries.Remove(entry.Id);
        }

        return dead;
    }

    public List<ResidentEntry> RemoveAll()
    {
        var all = new List<ResidentEntry>(_entries.Count);
        foreach (var entry in _entries.Values)
        {
            all.Add(entry);
        }

        _entries.Clear();
        return all;
    }

    public List<ResidentModel> SnapshotResidents()
    {
        var residents = new List<ResidentModel>(_entries.Count);
        foreach (var entry in _entries.Values)
        {
            if (entry.Worker.IsHealthy)
            {
                residents.Add(entry.ToResident());
            }
        }

        return residents;
    }

    public (List<ResidentModel> Residents, Dictionary<ResidentModel, ResidentEntryId> EntryIds) TakePolicySnapshot()
    {
        var residents = new List<ResidentModel>(_entries.Count);
        var entryIds = new Dictionary<ResidentModel, ResidentEntryId>(_entries.Count, ReferenceEqualityComparer.Instance);
        foreach (var entry in _entries.Values)
        {
            if (entry.Worker.IsHealthy)
            {
                var resident = entry.ToResident();
                residents.Add(resident);
                entryIds.Add(resident, entry.Id);
            }
        }

        return (residents, entryIds);
    }
}
