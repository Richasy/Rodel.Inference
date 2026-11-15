// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Payloads;

namespace Rodel.Inference.Runtime.Onnx;

/// <summary>Where an installed ONNX Runtime GenAI payload tuple lives on disk.</summary>
/// <param name="Tuple">Which tuple this is.</param>
/// <param name="Directory">The directory both archives were extracted into.</param>
/// <param name="NativeDirectories">
/// Every directory that must be on the loader search path, discovered from the extracted archives'
/// contents rather than composed from asset names.
/// </param>
/// <remarks>
/// <see cref="NativeDirectories"/> holds the ONNX Runtime <c>lib</c> directory (with
/// <c>onnxruntime.dll</c> and, for a CUDA tuple, its provider libraries) and the GenAI <c>lib</c>
/// directory (with <c>onnxruntime-genai.dll</c> and, for a CUDA tuple, <c>onnxruntime-genai-cuda.dll</c>).
/// Both must be added before the first P/Invoke, exactly as the verified proof did.
/// </remarks>
public sealed record OnnxGenAiPayload(
    OnnxGenAiPayloadTuple Tuple,
    string Directory,
    IReadOnlyList<string> NativeDirectories);

/// <summary>
/// Acquires ONNX Runtime GenAI payload tuples and finds the native libraries inside them.
/// </summary>
/// <remarks>
/// <para>
/// <b>A composite payload, kept separate from the <c>rin probe</c> ONNX Runtime store.</b> This
/// installs <em>two</em> archives — the ONNX Runtime and the ONNX Runtime GenAI generation library —
/// into one version-locked directory, so a generation worker has both the runtime and the library
/// that drives it. The probe store (<see cref="OnnxPayloadStore"/>) installs a single ONNX Runtime
/// archive for enumeration, and this one does not touch its directories: install names here are
/// prefixed <c>onnxgenai-</c>, which the probe store's <c>onnxruntime-</c> parser skips, so
/// <c>rin probe --install</c> is unaffected.
/// </para>
/// <para>
/// Fetching, verification and the installation record all come from the shared payload layer, and
/// the record lists <em>both</em> assets — a record naming only one would describe half of what the
/// worker is about to execute. Nothing about integrity is decided here.
/// </para>
/// </remarks>
public sealed class OnnxGenAiPayloadStore
{
    /// <summary>The ONNX Runtime library the runtime archive exists to provide.</summary>
    public const string RuntimeLibraryName = "onnxruntime.dll";

    /// <summary>The generation library the GenAI archive exists to provide.</summary>
    public const string GenAiLibraryName = "onnxruntime-genai.dll";

    /// <summary>The ONNX Runtime CUDA execution provider an accelerated tuple additionally requires.</summary>
    public const string CudaProviderLibraryName = "onnxruntime_providers_cuda.dll";

    /// <summary>The GenAI CUDA library an accelerated tuple additionally requires.</summary>
    public const string GenAiCudaLibraryName = "onnxruntime-genai-cuda.dll";

    private readonly PayloadFetcher _fetcher;
    private readonly ReleaseCatalog _onnxRuntimeReleases;
    private readonly ReleaseCatalog _genAiReleases;
    private readonly string _rootPath;

    /// <summary>Creates a payload store.</summary>
    /// <param name="http">Client used for downloads. Must send a user agent; GitHub requires one.</param>
    /// <param name="rootPath">Directory payload tuples are installed under.</param>
    public OnnxGenAiPayloadStore(HttpClient http, string rootPath)
    {
        ArgumentNullException.ThrowIfNull(http);
        ArgumentException.ThrowIfNullOrWhiteSpace(rootPath);
        _fetcher = new PayloadFetcher(http);
        _onnxRuntimeReleases = new ReleaseCatalog(http, OnnxGenAiPayloadTuple.OnnxRuntimeRepository);
        _genAiReleases = new ReleaseCatalog(http, OnnxGenAiPayloadTuple.GenAiRepository);
        _rootPath = Path.GetFullPath(rootPath);
    }

    /// <summary>Resolves the directory a tuple installs into.</summary>
    /// <param name="tuple">Which tuple.</param>
    /// <returns>The absolute directory path.</returns>
    /// <remarks>
    /// The name carries both locked versions and the tuple id, so several tuples coexist and a
    /// version bump lands in a new directory rather than corrupting an existing one. The
    /// <c>onnxgenai-</c> prefix is what keeps it out of the probe store's view.
    /// </remarks>
    public string GetInstallDirectory(OnnxGenAiPayloadTuple tuple) => Path.Combine(
        _rootPath,
        $"onnxgenai-{OnnxGenAiPayloadTuple.OnnxRuntimeVersion}-{OnnxGenAiPayloadTuple.GenAiVersion}-{tuple.Id}");

    /// <summary>
    /// Finds an already-installed tuple.
    /// </summary>
    /// <param name="tuple">Which tuple.</param>
    /// <returns>The payload, or null when it is not installed.</returns>
    public OnnxGenAiPayload? Find(OnnxGenAiPayloadTuple tuple)
    {
        var directory = GetInstallDirectory(tuple);
        var natives = FindComplete(directory, tuple);
        return natives is null ? null : new OnnxGenAiPayload(tuple, directory, natives);
    }

    /// <summary>
    /// Installs a tuple, unless it is already present.
    /// </summary>
    /// <param name="tuple">Which tuple.</param>
    /// <param name="progress">Receives download progress.</param>
    /// <param name="cancellationToken">Cancels the installation.</param>
    /// <returns>The installed payload.</returns>
    /// <exception cref="InvalidOperationException">A release publishes no matching asset.</exception>
    /// <exception cref="InvalidDataException">An archive is not what the release published.</exception>
    public async ValueTask<OnnxGenAiPayload> InstallAsync(
        OnnxGenAiPayloadTuple tuple,
        IProgress<PayloadProgress>? progress = null,
        CancellationToken cancellationToken = default)
    {
        if (Find(tuple) is { } existing)
        {
            return existing;
        }

        // Both releases are resolved by their locked tags rather than "latest", because the two
        // versions are one decision - see OnnxGenAiPayloadTuple.
        var onnxRuntime = await _onnxRuntimeReleases
            .GetByTagAsync("v" + OnnxGenAiPayloadTuple.OnnxRuntimeVersion, cancellationToken)
            .ConfigureAwait(false);
        var genAi = await _genAiReleases
            .GetByTagAsync("v" + OnnxGenAiPayloadTuple.GenAiVersion, cancellationToken)
            .ConfigureAwait(false);

        var runtimeAsset = onnxRuntime.Find(tuple.OnnxRuntimeAsset)
            ?? throw new InvalidOperationException(
                $"ONNX Runtime {OnnxGenAiPayloadTuple.OnnxRuntimeVersion} publishes no asset named "
                + $"'{tuple.OnnxRuntimeAsset}'. Available: {onnxRuntime.DescribeAssets()}");

        var genAiAsset = genAi.Find(tuple.GenAiAsset)
            ?? throw new InvalidOperationException(
                $"ONNX Runtime GenAI {OnnxGenAiPayloadTuple.GenAiVersion} publishes no asset named "
                + $"'{tuple.GenAiAsset}'. Available: {genAi.DescribeAssets()}");

        var directory = GetInstallDirectory(tuple);
        var staging = directory + ".partial";

        await PayloadStaging.PrepareAsync(staging, cancellationToken).ConfigureAwait(false);

        List<PayloadAssetRecord> installed;
        try
        {
            // Both archives extract into the same staging directory. Each archive nests everything
            // under its own versioned folder, so their contents do not collide, and the native
            // directories are found afterwards by their contents.
            installed =
            [
                await _fetcher.InstallAsync(runtimeAsset, staging, progress, cancellationToken).ConfigureAwait(false),
                await _fetcher.InstallAsync(genAiAsset, staging, progress, cancellationToken).ConfigureAwait(false),
            ];
        }
        catch
        {
            PayloadStaging.Discard(staging);
            throw;
        }

        // Validate completeness in the staging directory, before publishing. A composite payload is
        // only usable when every native library the tuple needs is present - both generic libraries,
        // and for an accelerated tuple the CUDA provider and GenAI CUDA libraries too. A rejected
        // extraction is discarded and never published, so an incomplete payload leaves no install
        // directory for the next run to mistake for a working one.
        var stagedNatives = FindComplete(staging, tuple);
        if (stagedNatives is null)
        {
            PayloadStaging.Discard(staging);
            throw new InvalidOperationException(
                $"Payload tuple '{tuple.Id}' verified and extracted, but is missing one or more of the "
                + $"native libraries it requires ({string.Join(", ", RequiredLibraries(tuple))}). "
                + "Anti-virus software quarantining an extracted library is the usual cause; check its "
                + "quarantine before re-downloading.");
        }

        // Write the install record into staging so the published directory is complete the instant it
        // appears, rather than existing briefly without its record.
        await PayloadRecord.WriteAsync(staging, installed, cancellationToken).ConfigureAwait(false);

        await PayloadStaging.PublishAsync(staging, directory, cancellationToken).ConfigureAwait(false);

        var natives = FindComplete(directory, tuple)
            ?? throw new InvalidOperationException(
                $"Payload tuple '{tuple.Id}' was published but no longer reports as complete, which "
                + "indicates a native library was removed between validation and publish.");

        return new OnnxGenAiPayload(tuple, directory, natives);
    }

    /// <summary>
    /// Locates the native directories of an installed tuple, but only when it is complete.
    /// </summary>
    /// <param name="directory">The tuple directory.</param>
    /// <param name="tuple">The tuple, which decides which libraries are required.</param>
    /// <returns>
    /// The distinct directories to add to the loader search path, or null when any required library
    /// is missing.
    /// </returns>
    /// <remarks>
    /// <para>
    /// <b>Discovered from the archives' contents, never composed from asset names.</b> The GenAI
    /// archive extracts to a folder named for the flavour that does not always match the asset —
    /// upstream's <c>-winml</c> asset extracts to a <c>-cuda</c> directory (ADR 0022) — so a path
    /// built from the asset name would point at the wrong place. Searching for the library files
    /// finds each directory wherever it landed.
    /// </para>
    /// <para>
    /// <b>Completeness is the tuple's, not "any one library".</b> A composite payload needs both the
    /// ONNX Runtime and the generation library; an accelerated tuple additionally needs the CUDA
    /// provider and the GenAI CUDA library, because without them a CUDA load fails deep inside a real
    /// worker rather than at install. Any one required library missing makes the whole payload
    /// unusable, so this returns null rather than a partial set.
    /// </para>
    /// </remarks>
    public static IReadOnlyList<string>? FindComplete(string directory, OnnxGenAiPayloadTuple tuple)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(directory);

        if (!Directory.Exists(directory))
        {
            return null;
        }

        var directories = new List<string>(2);

        foreach (var library in RequiredLibraries(tuple))
        {
            var found = Directory
                .EnumerateFiles(directory, library, SearchOption.AllDirectories)
                .Select(Path.GetDirectoryName)
                .FirstOrDefault(path => path is { Length: > 0 });

            if (found is not { Length: > 0 })
            {
                // A required library is absent: the payload is incomplete and must not be used.
                return null;
            }

            if (!directories.Contains(found, StringComparer.OrdinalIgnoreCase))
            {
                directories.Add(found);
            }
        }

        return directories;
    }

    /// <summary>The native libraries a tuple must carry to be usable.</summary>
    /// <param name="tuple">The tuple.</param>
    /// <returns>The required library file names.</returns>
    public static IReadOnlyList<string> RequiredLibraries(OnnxGenAiPayloadTuple tuple) =>
        tuple.IsAccelerated
            ? [RuntimeLibraryName, GenAiLibraryName, CudaProviderLibraryName, GenAiCudaLibraryName]
            : [RuntimeLibraryName, GenAiLibraryName];
}
