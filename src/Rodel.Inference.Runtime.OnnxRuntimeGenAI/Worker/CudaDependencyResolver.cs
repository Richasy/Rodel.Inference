// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Globalization;

namespace Rodel.Inference.Runtime.Onnx;

/// <summary>What a CUDA tuple's toolkit dependency directories resolved to on this machine.</summary>
/// <param name="Directories">
/// The trusted CUDA installation <c>bin</c> directories to add to the loader search path, or empty
/// when the tuple needs none (the CPU tuple) or when none could be found.
/// </param>
/// <param name="Failure">
/// The exact reason no qualifying directory was found, naming the required libraries, or null when
/// resolution succeeded (including the CPU tuple, which requires nothing).
/// </param>
internal readonly record struct CudaDependencyResolution(IReadOnlyList<string> Directories, string? Failure)
{
    /// <summary>A resolution that adds no directory and reports no failure, for a tuple needing none.</summary>
    public static CudaDependencyResolution None { get; } = new([], null);
}

/// <summary>
/// The machine facts a <see cref="CudaDependencyResolver"/> reads, behind a seam so the resolver can
/// be asserted with an injected environment and filesystem — no CUDA on the test machine.
/// </summary>
internal interface ICudaToolkitEnvironment
{
    /// <summary>The names of every environment variable, for <c>CUDA_PATH_V*</c> discovery.</summary>
    IEnumerable<string> VariableNames { get; }

    /// <summary>The value of an environment variable, or null when it is not set.</summary>
    string? GetVariable(string name);

    /// <summary>The 64-bit Program Files directory, or null when it is unknown.</summary>
    string? ProgramFilesDirectory { get; }

    /// <summary>Whether a directory exists.</summary>
    bool DirectoryExists(string path);

    /// <summary>The immediate subdirectories of a directory, or empty when it does not exist.</summary>
    IEnumerable<string> EnumerateDirectories(string path);

    /// <summary>Whether a file exists.</summary>
    bool FileExists(string path);
}

/// <summary>
/// Finds the trusted CUDA toolkit directory a CUDA payload's execution provider needs on the loader
/// search path.
/// </summary>
/// <remarks>
/// <para>
/// <b>The secure loader is why this exists.</b> <see cref="OnnxNativeLoader"/> deliberately calls
/// <c>SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_DEFAULT_DIRS)</c>, which removes the broad
/// process <c>PATH</c> from the search so a payload cannot pick up an arbitrary DLL from anywhere on
/// the machine. That is correct, and it means the CUDA runtime libraries the provider imports —
/// <c>cublas64_&lt;major&gt;.dll</c> and <c>cublasLt64_&lt;major&gt;.dll</c> — are <em>not</em> found
/// automatically: the official ONNX Runtime release archive does not carry them, and the CUDA
/// toolkit that does lives outside the payload. Its directory must be added explicitly, exactly as
/// the verified proof did when it added <c>…\CUDA\v12.9\bin</c> alongside the two payload
/// <c>lib</c> directories.
/// </para>
/// <para>
/// <b>Behavioural, never a driver-version table.</b> The decision is made by looking for the exact
/// runtime libraries the tuple's provider imports, not by reading a driver version — the same
/// discipline the CUDA 13 versus 12 tuple choice already follows (see <see cref="OnnxGenAiVariant"/>).
/// On the RTX 4090 the proof measured, the display driver's UMD reports 13.3 while only the CUDA 12.9
/// toolkit is installed, so the CUDA 12 build's <c>cublas64_12.dll</c> is present and the CUDA 13
/// build's <c>cublas64_13.dll</c> is absent — a driver of 13.3 does not imply a toolkit of 13.
/// </para>
/// <para>
/// <b>Only trusted CUDA roots are searched.</b> Version-specific <c>CUDA_PATH_V*</c> variables and
/// <c>CUDA_PATH</c>, then the standard <c>%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v*</c>
/// installations — never the whole <c>PATH</c>, which would defeat the secure loader, and with no
/// user-configurable knob to widen it.
/// </para>
/// </remarks>
internal static class CudaDependencyResolver
{
    private const string ToolkitParentRelative = @"NVIDIA GPU Computing Toolkit\CUDA";
    private const string VersionedVariablePrefix = "CUDA_PATH_V";
    private const string UnversionedVariable = "CUDA_PATH";

    /// <summary>The CUDA major versions a diagnostic message probes for, to name a mismatched toolkit.</summary>
    private static readonly int[] KnownMajors = [13, 12, 11];

    /// <summary>The maximum number of standard-location installs scanned, newest first.</summary>
    private const int MaxScannedInstalls = 8;

    /// <summary>
    /// Resolves the CUDA toolkit dependency directories a tuple needs on the loader search path.
    /// </summary>
    /// <param name="tuple">The payload tuple whose provider is about to be loaded.</param>
    /// <param name="environment">The machine environment and filesystem to read.</param>
    /// <returns>
    /// The directories to add, or <see cref="CudaDependencyResolution.None"/> for a tuple needing
    /// none, or a resolution carrying the exact reason no qualifying directory was found.
    /// </returns>
    public static CudaDependencyResolution Resolve(OnnxGenAiPayloadTuple tuple, ICudaToolkitEnvironment environment)
    {
        ArgumentNullException.ThrowIfNull(environment);

        if (tuple.CudaMajor is not { } major)
        {
            // A CPU tuple imports no CUDA runtime, so it needs no toolkit directory.
            return CudaDependencyResolution.None;
        }

        var required = RequiredLibraries(major);
        var searched = new List<string>();

        foreach (var binDirectory in CandidateBinDirectories(environment))
        {
            if (!searched.Contains(binDirectory, StringComparer.OrdinalIgnoreCase))
            {
                searched.Add(binDirectory);
            }

            if (required.All(name => environment.FileExists(Path.Combine(binDirectory, name))))
            {
                return new CudaDependencyResolution([binDirectory], null);
            }
        }

        return new CudaDependencyResolution([], Diagnose(major, required, searched, environment));
    }

    /// <summary>The CUDA runtime libraries a build of a given major imports and needs on the path.</summary>
    /// <param name="cudaMajor">The CUDA major version the payload's ONNX Runtime was built against.</param>
    /// <returns>The required library file names.</returns>
    /// <remarks>
    /// The minimum set the CUDA execution provider's PE imports name, keyed by the toolkit major
    /// alone: cuBLAS and cuBLASLt. Their file names carry the major (<c>cublas64_12.dll</c> versus
    /// <c>cublas64_13.dll</c>), which is why a CUDA 12 toolkit cannot satisfy a CUDA 13 build.
    /// </remarks>
    public static IReadOnlyList<string> RequiredLibraries(int cudaMajor) =>
    [
        string.Create(CultureInfo.InvariantCulture, $"cublas64_{cudaMajor}.dll"),
        string.Create(CultureInfo.InvariantCulture, $"cublasLt64_{cudaMajor}.dll"),
    ];

    private static IEnumerable<string> CandidateBinDirectories(ICudaToolkitEnvironment environment)
    {
        // Version-specific CUDA_PATH_V* first: each names an exact toolkit and is the strongest
        // signal a user or the installer has left. Newest name first, so the highest installed
        // toolkit that qualifies is preferred.
        var versioned = environment.VariableNames
            .Where(name => name.StartsWith(VersionedVariablePrefix, StringComparison.OrdinalIgnoreCase))
            .OrderByDescending(name => name, StringComparer.OrdinalIgnoreCase);

        foreach (var name in versioned)
        {
            if (BinOf(environment.GetVariable(name)) is { } bin && environment.DirectoryExists(bin))
            {
                yield return bin;
            }
        }

        // Then the unversioned CUDA_PATH, which points at whichever toolkit is "current".
        if (BinOf(environment.GetVariable(UnversionedVariable)) is { } cudaPathBin
            && environment.DirectoryExists(cudaPathBin))
        {
            yield return cudaPathBin;
        }

        // Finally the standard install location, newest first and bounded, so a machine with no
        // environment variable set is still served without ever walking the whole PATH.
        if (environment.ProgramFilesDirectory is { Length: > 0 } programFiles)
        {
            var toolkitRoot = Path.Combine(programFiles, ToolkitParentRelative);
            var installs = environment.EnumerateDirectories(toolkitRoot)
                .Where(directory => Path.GetFileName(directory).StartsWith('v'))
                .OrderByDescending(Path.GetFileName, StringComparer.OrdinalIgnoreCase)
                .Take(MaxScannedInstalls);

            foreach (var install in installs)
            {
                var bin = Path.Combine(install, "bin");
                if (environment.DirectoryExists(bin))
                {
                    yield return bin;
                }
            }
        }

        static string? BinOf(string? root) =>
            root is { Length: > 0 } ? Path.Combine(root, "bin") : null;
    }

    private static string Diagnose(
        int major,
        IReadOnlyList<string> required,
        List<string> searched,
        ICudaToolkitEnvironment environment)
    {
        var names = string.Join(", ", required);

        if (searched.Count == 0)
        {
            return string.Create(
                CultureInfo.InvariantCulture,
                $"This build needs the CUDA {major} runtime libraries ({names}) on the loader search "
                + $"path, but no CUDA toolkit installation was found. Install the CUDA {major}.x "
                + $"toolkit, or set CUDA_PATH to a CUDA {major}.x installation.");
        }

        var where = string.Join(", ", searched);
        var message = string.Create(
            CultureInfo.InvariantCulture,
            $"This build needs the CUDA {major} runtime libraries ({names}) on the loader search "
            + $"path, but none of the CUDA installations searched supply them. Searched: {where}.");

        // Naming a different-major toolkit that is present is the exact shape the RTX 4090 proof hit:
        // a CUDA 12.9 toolkit is installed, the CUDA 13 build imports cublas64_13.dll, and the
        // installed cublas64_12.dll cannot satisfy it. Saying so turns "failed to load shared
        // library" into a diagnosis.
        if (FindPresentMajor(major, searched, environment) is { } present)
        {
            message += string.Create(
                CultureInfo.InvariantCulture,
                $" A CUDA {present} toolkit is installed there, which cannot satisfy a CUDA {major} "
                + $"build: it carries cublas64_{present}.dll, not cublas64_{major}.dll. A driver whose "
                + $"reported version is {major}.x does not imply a CUDA {major} toolkit is installed.");
        }

        return message;
    }

    private static int? FindPresentMajor(
        int major,
        List<string> searched,
        ICudaToolkitEnvironment environment)
    {
        foreach (var candidate in KnownMajors)
        {
            if (candidate == major)
            {
                continue;
            }

            var probe = string.Create(CultureInfo.InvariantCulture, $"cublas64_{candidate}.dll");
            if (searched.Any(directory => environment.FileExists(Path.Combine(directory, probe))))
            {
                return candidate;
            }
        }

        return null;
    }
}

/// <summary>The real machine's environment and filesystem, for <see cref="CudaDependencyResolver"/>.</summary>
internal sealed class CudaToolkitEnvironment : ICudaToolkitEnvironment
{
    /// <summary>The shared instance reading the running machine.</summary>
    public static CudaToolkitEnvironment Machine { get; } = new();

    private CudaToolkitEnvironment()
    {
    }

    public IEnumerable<string> VariableNames
    {
        get
        {
            foreach (var key in Environment.GetEnvironmentVariables().Keys)
            {
                if (key is string name)
                {
                    yield return name;
                }
            }
        }
    }

    public string? GetVariable(string name) => Environment.GetEnvironmentVariable(name);

    public string? ProgramFilesDirectory
    {
        get
        {
            var path = Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles);
            return path is { Length: > 0 } ? path : null;
        }
    }

    public bool DirectoryExists(string path) => Directory.Exists(path);

    public IEnumerable<string> EnumerateDirectories(string path)
    {
        if (!Directory.Exists(path))
        {
            return [];
        }

        try
        {
            return Directory.EnumerateDirectories(path);
        }
        catch (Exception failure) when (failure is IOException or UnauthorizedAccessException)
        {
            return [];
        }
    }

    public bool FileExists(string path) => File.Exists(path);
}
