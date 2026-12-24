// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference.Core;

/// <summary>
/// Per-digest in-process and cross-process exclusive ownership covering inspect -> resume -> write
/// -> verify -> publish without holding the global store mutation lock.
/// </summary>
internal sealed class BlobAcquisitionLock : IAsyncDisposable
{
    private static readonly Lock RegistrySync = new();
    private static readonly StringComparer PathComparer = OperatingSystem.IsWindows()
        ? StringComparer.OrdinalIgnoreCase
        : StringComparer.Ordinal;

    private static readonly Dictionary<string, GateEntry> Gates = new(PathComparer);

    private readonly string _lockPath;
    private readonly GateEntry _gate;
    private FileStream? _fileLock;
    private bool _disposed;

    private BlobAcquisitionLock(string lockPath, GateEntry gate, FileStream fileLock)
    {
        _lockPath = lockPath;
        _gate = gate;
        _fileLock = fileLock;
    }

    internal static async ValueTask<BlobAcquisitionLock> AcquireAsync(
        ModelStoreLayout layout,
        string normalizedKey,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(layout);
        ArgumentException.ThrowIfNullOrWhiteSpace(normalizedKey);

        Directory.CreateDirectory(layout.BlobLocksPath);
        var lockPath = Path.GetFullPath(Path.Combine(layout.BlobLocksPath, normalizedKey + ".lock"));
        var gate = AcquireGateReference(lockPath);
        var entered = false;

        try
        {
            await gate.Semaphore.WaitAsync(cancellationToken).ConfigureAwait(false);
            entered = true;

            var stream = await OpenExclusiveFileLockAsync(lockPath, cancellationToken).ConfigureAwait(false);
            return new BlobAcquisitionLock(lockPath, gate, stream);
        }
        catch
        {
            if (entered)
            {
                gate.Semaphore.Release();
            }

            ReleaseGateReference(lockPath, gate);
            throw;
        }
    }

    public ValueTask DisposeAsync()
    {
        if (_disposed)
        {
            return ValueTask.CompletedTask;
        }

        _disposed = true;
        try
        {
            _fileLock?.Dispose();
            _fileLock = null;
        }
        finally
        {
            _gate.Semaphore.Release();
            ReleaseGateReference(_lockPath, _gate);
        }

        return ValueTask.CompletedTask;
    }

    private static async ValueTask<FileStream> OpenExclusiveFileLockAsync(
        string lockPath,
        CancellationToken cancellationToken)
    {
        while (true)
        {
            cancellationToken.ThrowIfCancellationRequested();
            try
            {
                // Do not delete on close: another process may already be waiting on this inode.
                return new FileStream(lockPath, FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.None);
            }
            catch (IOException error) when ((error.HResult & 0xffff) is 11 or 32 or 33)
            {
                await Task.Delay(TimeSpan.FromMilliseconds(20), cancellationToken).ConfigureAwait(false);
            }
        }
    }

    private static GateEntry AcquireGateReference(string lockPath)
    {
        lock (RegistrySync)
        {
            if (!Gates.TryGetValue(lockPath, out var entry))
            {
                entry = new GateEntry();
                Gates.Add(lockPath, entry);
            }

            entry.RefCount++;
            return entry;
        }
    }

    private static void ReleaseGateReference(string lockPath, GateEntry entry)
    {
        lock (RegistrySync)
        {
            entry.RefCount--;
            if (entry.RefCount == 0 && Gates.TryGetValue(lockPath, out var current) && ReferenceEquals(current, entry))
            {
                Gates.Remove(lockPath);
                entry.Semaphore.Dispose();
            }
        }
    }

    private sealed class GateEntry
    {
        public SemaphoreSlim Semaphore { get; } = new(1, 1);

        public int RefCount { get; set; }
    }
}

/// <summary>
/// Transaction-scoped OS-backed acquisition pins that prevent concurrent GC from deleting blobs
/// acquired or imported before <see cref="ModelStore.CommitAsync"/> publishes a manifest.
/// </summary>
internal sealed class AcquisitionPinScope : IDisposable
{
    private static readonly AsyncLocal<AcquisitionPinScope?> AmbientScope = new();

    private readonly Lock _sync = new();
    private readonly AcquisitionPinScope? _previousAmbient;
    private readonly Dictionary<string, BlobPinHandle> _pins = new(StringComparer.OrdinalIgnoreCase);
    private bool _disposed;

    internal AcquisitionPinScope(ModelStoreLayout layout, bool attachAmbient = true)
    {
        ArgumentNullException.ThrowIfNull(layout);
        Layout = layout;
        if (attachAmbient)
        {
            _previousAmbient = AmbientScope.Value;
            AmbientScope.Value = this;
        }
    }

    internal ModelStoreLayout Layout { get; }

    internal static AcquisitionPinScope? TryGetAmbient(ModelStoreLayout layout)
    {
        var current = AmbientScope.Value;
        while (current is not null)
        {
            if (!current._disposed
                && string.Equals(current.Layout.RootPath, layout.RootPath, StringComparison.OrdinalIgnoreCase))
            {
                return current;
            }

            current = current._previousAmbient;
        }

        return null;
    }

    internal void Pin(string digest)
    {
        if (!ModelStoreLayout.TryNormalizeDigest(digest, out var normalized))
        {
            throw new ArgumentException($"Not a well-formed sha256 digest: '{digest}'.", nameof(digest));
        }

        if (HasPin(normalized))
        {
            return;
        }

        var handle = BlobPinRegistry.CreatePin(Layout, normalized);
        AttachPin(normalized, handle);
    }

    internal async ValueTask PinAsync(string digest, CancellationToken cancellationToken = default)
    {
        if (!ModelStoreLayout.TryNormalizeDigest(digest, out var normalized))
        {
            throw new ArgumentException($"Not a well-formed sha256 digest: '{digest}'.", nameof(digest));
        }

        if (HasPin(normalized))
        {
            return;
        }

        var handle = await BlobPinRegistry.CreatePinAsync(Layout, normalized, cancellationToken).ConfigureAwait(false);
        AttachPin(normalized, handle);
    }

    private bool HasPin(string normalized)
    {
        lock (_sync)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            return _pins.ContainsKey(normalized);
        }
    }

    private void AttachPin(string normalized, BlobPinHandle handle)
    {
        var attached = false;
        var disposed = false;
        lock (_sync)
        {
            if (_disposed)
            {
                disposed = true;
            }
            else
            {
                attached = _pins.TryAdd(normalized, handle);
            }
        }

        if (!attached)
        {
            handle.Dispose();
            ObjectDisposedException.ThrowIf(disposed, this);
        }
    }

    public void Dispose()
    {
        List<BlobPinHandle> toRelease;
        lock (_sync)
        {
            if (_disposed)
            {
                return;
            }

            _disposed = true;
            toRelease = [.. _pins.Values];
            _pins.Clear();
        }

        if (ReferenceEquals(AmbientScope.Value, this))
        {
            AmbientScope.Value = _previousAmbient;
        }

        foreach (var handle in toRelease)
        {
            handle.Dispose();
        }
    }
}

internal sealed class BlobPinHandle : IDisposable
{
    private readonly string _pinsDirectory;
    private readonly string _normalizedKey;
    private readonly string _pinPath;
    private FileStream? _stream;
    private bool _disposed;

    internal BlobPinHandle(string pinsDirectory, string normalizedKey, string pinPath, FileStream stream)
    {
        _pinsDirectory = pinsDirectory;
        _normalizedKey = normalizedKey;
        _pinPath = pinPath;
        _stream = stream;
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        try
        {
            _stream?.Dispose();
            _stream = null;
            if (File.Exists(_pinPath))
            {
                File.Delete(_pinPath);
            }
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
            // Stale unlocked pin files are reclaimed automatically on the next GC scan.
        }
        finally
        {
            BlobPinRegistry.ReleaseInProcess(_pinsDirectory, _normalizedKey);
        }
    }
}

internal static class BlobPinRegistry
{
    private static readonly Lock Sync = new();
    private static readonly StringComparer PathComparer = OperatingSystem.IsWindows()
        ? StringComparer.OrdinalIgnoreCase
        : StringComparer.Ordinal;

    private static readonly Dictionary<string, Dictionary<string, int>> InProcessPins = new(PathComparer);

    internal static IDisposable PinOrAttach(
        ModelStoreLayout layout,
        string digest,
        AcquisitionPinScope? explicitScope = null)
    {
        if (explicitScope is not null)
        {
            explicitScope.Pin(digest);
            return NoOpDisposable.Instance;
        }

        if (AcquisitionPinScope.TryGetAmbient(layout) is { } ambient)
        {
            ambient.Pin(digest);
            return NoOpDisposable.Instance;
        }

        if (!ModelStoreLayout.TryNormalizeDigest(digest, out var normalized))
        {
            throw new ArgumentException($"Not a well-formed sha256 digest: '{digest}'.", nameof(digest));
        }

        return CreatePin(layout, normalized);
    }

    internal static async ValueTask<IDisposable> PinOrAttachAsync(
        ModelStoreLayout layout,
        string digest,
        AcquisitionPinScope? explicitScope = null,
        CancellationToken cancellationToken = default)
    {
        if (explicitScope is not null)
        {
            await explicitScope.PinAsync(digest, cancellationToken).ConfigureAwait(false);
            return NoOpDisposable.Instance;
        }

        if (AcquisitionPinScope.TryGetAmbient(layout) is { } ambient)
        {
            await ambient.PinAsync(digest, cancellationToken).ConfigureAwait(false);
            return NoOpDisposable.Instance;
        }

        if (!ModelStoreLayout.TryNormalizeDigest(digest, out var normalized))
        {
            throw new ArgumentException($"Not a well-formed sha256 digest: '{digest}'.", nameof(digest));
        }

        return await CreatePinAsync(layout, normalized, cancellationToken).ConfigureAwait(false);
    }

    internal static BlobPinHandle CreatePin(ModelStoreLayout layout, string normalizedKey)
    {
        // Serialize initial pin registration with StoreMutationLease so an in-flight RemoveAsync
        // or GC cannot snapshot pins before registration and delete the blob immediately after.
        // Lock order is strictly BlobAcquisitionLock -> StoreMutationLease; StoreMutationLease
        // holders never acquire BlobAcquisitionLock, so deadlocks are impossible.
        var leaseTask = StoreMutationLease.AcquireAsync(layout.RootPath, CancellationToken.None);
        using var lease = leaseTask.IsCompletedSuccessfully
            ? leaseTask.Result
            : leaseTask.AsTask().GetAwaiter().GetResult();
        return CreatePinLocked(layout, normalizedKey);
    }

    internal static async ValueTask<BlobPinHandle> CreatePinAsync(
        ModelStoreLayout layout,
        string normalizedKey,
        CancellationToken cancellationToken = default)
    {
        // Serialize initial pin registration with StoreMutationLease so an in-flight RemoveAsync
        // or GC cannot snapshot pins before registration and delete the blob immediately after.
        await using var lease = await StoreMutationLease
            .AcquireAsync(layout.RootPath, cancellationToken)
            .ConfigureAwait(false);
        return CreatePinLocked(layout, normalizedKey);
    }

    private static BlobPinHandle CreatePinLocked(ModelStoreLayout layout, string normalizedKey)
    {
        var pinsDirectory = Path.GetFullPath(layout.PinsPath);
        Directory.CreateDirectory(pinsDirectory);
        var normalizedLower = normalizedKey.ToLowerInvariant();
        var pinPath = Path.Combine(pinsDirectory, $"{normalizedLower}.{Guid.NewGuid():N}.pin");

        RegisterInProcess(pinsDirectory, normalizedLower);
        try
        {
            // FileShare.None gives cross-process crash-recoverable liveness: the OS closes the handle
            // if the process terminates abnormally, letting GC detect and sweep stale pins.
            var stream = new FileStream(pinPath, FileMode.CreateNew, FileAccess.ReadWrite, FileShare.None);
            return new BlobPinHandle(pinsDirectory, normalizedLower, pinPath, stream);
        }
        catch
        {
            ReleaseInProcess(pinsDirectory, normalizedLower);
            throw;
        }
    }

    internal static HashSet<string> CollectActivePinnedDigests(ModelStoreLayout layout, out bool scanComplete)
    {
        scanComplete = true;
        var pinned = new HashSet<string>(StringComparer.Ordinal);
        var pinsDirectory = Path.GetFullPath(layout.PinsPath);

        lock (Sync)
        {
            if (InProcessPins.TryGetValue(pinsDirectory, out var active))
            {
                foreach (var key in active.Keys)
                {
                    if (ArtifactIdentity.TryCanonicalizeDigest(key, out var canonical))
                    {
                        pinned.Add(canonical);
                    }
                }
            }
        }

        if (!Directory.Exists(pinsDirectory))
        {
            return pinned;
        }

        try
        {
            foreach (var pinPath in Directory.EnumerateFiles(pinsDirectory, "*.pin"))
            {
                var fileName = Path.GetFileName(pinPath);
                if (!TryParsePinDigest(fileName, out var canonicalDigest))
                {
                    scanComplete = false;
                    return pinned;
                }

                if (pinned.Contains(canonicalDigest))
                {
                    continue;
                }

                try
                {
                    // If an exclusive open succeeds, no live process holds this pin (crashed owner).
                    using (new FileStream(pinPath, FileMode.Open, FileAccess.ReadWrite, FileShare.None))
                    {
                    }

                    TryDeleteFile(pinPath);
                }
                catch (FileNotFoundException)
                {
                    // Released cleanly by its owner between enumeration and probe.
                }
                catch (IOException)
                {
                    // Exclusive handle held by a live process: keep this digest protected.
                    pinned.Add(canonicalDigest);
                }
                catch (UnauthorizedAccessException)
                {
                    // Fail-closed: cannot prove the pin is stale, so protect its digest.
                    pinned.Add(canonicalDigest);
                }
            }
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
            scanComplete = false;
        }

        return pinned;
    }

    internal static void ReleaseInProcess(string pinsDirectory, string normalizedKey)
    {
        lock (Sync)
        {
            if (!InProcessPins.TryGetValue(pinsDirectory, out var active)
                || !active.TryGetValue(normalizedKey, out var count))
            {
                return;
            }

            if (count <= 1)
            {
                active.Remove(normalizedKey);
                if (active.Count == 0)
                {
                    InProcessPins.Remove(pinsDirectory);
                }
            }
            else
            {
                active[normalizedKey] = count - 1;
            }
        }
    }

    private static void RegisterInProcess(string pinsDirectory, string normalizedKey)
    {
        lock (Sync)
        {
            if (!InProcessPins.TryGetValue(pinsDirectory, out var active))
            {
                active = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
                InProcessPins.Add(pinsDirectory, active);
            }

            active[normalizedKey] = active.GetValueOrDefault(normalizedKey) + 1;
        }
    }

    private static bool TryParsePinDigest(string fileName, out string canonicalDigest)
    {
        canonicalDigest = string.Empty;
        var firstDot = fileName.IndexOf('.', StringComparison.Ordinal);
        if (firstDot <= 0)
        {
            return false;
        }

        var prefix = fileName[..firstDot];
        return ArtifactIdentity.TryCanonicalizeDigest(prefix, out canonicalDigest);
    }

    private static bool TryDeleteFile(string path)
    {
        try
        {
            if (File.Exists(path))
            {
                File.Delete(path);
                return true;
            }

            return false;
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
            return false;
        }
    }

    private sealed class NoOpDisposable : IDisposable
    {
        public static readonly NoOpDisposable Instance = new();

        public void Dispose()
        {
        }
    }
}
