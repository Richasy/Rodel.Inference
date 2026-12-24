// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Microsoft.Win32;
using System.Runtime.InteropServices;

namespace Rodel.Inference.Runtime.Onnx;

/// <summary>An execution provider Windows delivered, ready to be registered.</summary>
/// <param name="ProviderName">The provider's name, as its package declares it.</param>
/// <param name="RegistrationName">A name unique across packages, used as the registration handle.</param>
/// <param name="LibraryPath">The absolute path to the provider library.</param>
/// <param name="LibraryDirectory">The directory holding it and its private dependencies.</param>
/// <param name="Package">The package that published it.</param>
/// <param name="PackageVersion">That package's version.</param>
public sealed record WindowsMlProvider(
    string ProviderName,
    string RegistrationName,
    string LibraryPath,
    string LibraryDirectory,
    string Package,
    string PackageVersion);

/// <summary>The shared ONNX Runtime Windows ML delivers.</summary>
/// <param name="Package">The package that published it.</param>
/// <param name="PackageVersion">That package's version.</param>
/// <param name="Directory">The directory holding <c>onnxruntime.dll</c>.</param>
public sealed record WindowsMlRuntime(string Package, string PackageVersion, string Directory);

/// <summary>
/// What Windows ML has already delivered to this machine.
/// </summary>
/// <remarks>
/// <para>
/// <b>Nothing here is downloaded, which is why ADR 0012 does not apply.</b> Vendor execution
/// providers arrive as Microsoft-signed MSIX packages through Windows Update, with
/// <c>PackageIntegrity Enforcement="on"</c> declared in their own manifests. That is a stronger
/// guarantee than a digest read from a REST API, and it is the platform rather than this project
/// that enforces it. The rule for bytes this project fetches is unchanged.
/// </para>
/// <para>
/// <b>Paths come from the package repository, never from directory enumeration.</b> Measured:
/// <c>C:\Program Files\WindowsApps</c> denies a listing to an ordinary process with
/// <see cref="UnauthorizedAccessException"/>, while a known file inside a package's public folder
/// opens without complaint. Enumerating that directory is therefore not a slower way of getting the
/// same answer — it is a way of getting none.
/// </para>
/// <para>
/// Read-only, best-effort, and silent about its own failures beyond recording them: a machine
/// without Windows ML is an ordinary machine, not a broken one.
/// </para>
/// </remarks>
public sealed class WindowsMlCatalog
{
    private const string PackageRepositoryPath =
        @"Software\Classes\Local Settings\Software\Microsoft\Windows\CurrentVersion\AppModel\Repository\Packages";

    private const string RootFolderValue = "PackageRootFolder";
    private const string ManifestFileName = "AppxManifest.xml";

    private WindowsMlCatalog(
        IReadOnlyList<WindowsMlProvider> providers,
        WindowsMlRuntime? runtime,
        IReadOnlyList<string> problems)
    {
        Providers = providers;
        Runtime = runtime;
        Problems = problems;
    }

    /// <summary>Every execution provider Windows ML has delivered for this architecture.</summary>
    public IReadOnlyList<WindowsMlProvider> Providers { get; }

    /// <summary>The shared ONNX Runtime, when one is installed.</summary>
    public WindowsMlRuntime? Runtime { get; }

    /// <summary>What could not be read, when something could not be.</summary>
    public IReadOnlyList<string> Problems { get; }

    /// <summary>An empty catalog, for a machine that has no Windows ML.</summary>
    private static WindowsMlCatalog Empty { get; } = new([], null, []);

    /// <summary>
    /// Reads what this machine has.
    /// </summary>
    /// <param name="process">The architecture this process runs as.</param>
    /// <returns>The providers and runtime that are loadable here.</returns>
    public static WindowsMlCatalog Read(Architecture process)
    {
        if (!OperatingSystem.IsWindows())
        {
            return Empty;
        }

        var providers = new List<WindowsMlProvider>();
        var problems = new List<string>();
        var runtimes = new List<(Version Order, WindowsMlRuntime Runtime)>();

        foreach (var (package, directory) in ReadPackageDirectories(problems))
        {
            string manifestXml;
            try
            {
                var manifestPath = Path.Combine(directory, ManifestFileName);
                if (!File.Exists(manifestPath))
                {
                    continue;
                }

                manifestXml = File.ReadAllText(manifestPath);
            }
            catch (Exception failure) when (failure is IOException or UnauthorizedAccessException)
            {
                continue;
            }

            var manifest = WindowsMlPackages.ParseManifest(manifestXml);
            if (manifest is null || !WindowsMlPackages.MatchesArchitecture(manifest, process))
            {
                continue;
            }

            foreach (var declaration in manifest.Providers)
            {
                var libraryDirectory = Path.Combine(directory, declaration.PublicFolder);
                var libraryPath = Path.Combine(libraryDirectory, declaration.LibraryFile);

                if (!File.Exists(libraryPath))
                {
                    problems.Add(
                        $"Package '{package}' publishes {declaration.ProviderName} as "
                        + $"'{declaration.LibraryFile}', which is not present in the package.");
                    continue;
                }

                providers.Add(new WindowsMlProvider(
                    declaration.ProviderName,
                    $"{manifest.Name}/{declaration.Id}",
                    libraryPath,
                    Path.GetDirectoryName(libraryPath) ?? libraryDirectory,
                    manifest.Name,
                    manifest.Version));
            }

            if (WindowsMlPackages.IsSharedRuntime(manifest)
                && File.Exists(Path.Combine(directory, OnnxPayloadStore.RuntimeLibraryName))
                && Version.TryParse(manifest.Version, out var order))
            {
                runtimes.Add((order, new WindowsMlRuntime(manifest.Name, manifest.Version, directory)));
            }
        }

        // Ordered so the answer does not depend on the order the repository happened to enumerate
        // in, which is the reproducibility rule this project already applies to eviction order.
        providers.Sort(static (left, right) =>
            string.CompareOrdinal(left.RegistrationName, right.RegistrationName));

        var newest = runtimes.Count == 0
            ? null
            : runtimes.OrderByDescending(entry => entry.Order).First().Runtime;

        return new WindowsMlCatalog(providers, newest, problems);
    }

    [System.Runtime.Versioning.SupportedOSPlatform("windows")]
    private static List<(string Package, string Directory)> ReadPackageDirectories(List<string> problems)
    {
        var found = new List<(string, string)>();

        try
        {
            using var repository = Registry.CurrentUser.OpenSubKey(PackageRepositoryPath);
            if (repository is null)
            {
                return found;
            }

            foreach (var name in repository.GetSubKeyNames())
            {
                using var package = repository.OpenSubKey(name);
                if (package?.GetValue(RootFolderValue) is string directory && directory.Length > 0)
                {
                    found.Add((name, directory));
                }
            }
        }
        catch (Exception failure) when (failure is System.Security.SecurityException
            or UnauthorizedAccessException
            or IOException)
        {
            problems.Add(
                "The installed package list could not be read, so any execution providers Windows "
                + $"delivered were not found: {failure.Message}");
        }

        return found;
    }
}
