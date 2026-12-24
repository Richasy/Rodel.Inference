// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Runtime.InteropServices;
using System.Xml.Linq;

namespace Rodel.Inference.Runtime.Onnx;

/// <summary>One execution provider a Windows ML package publishes.</summary>
/// <param name="Id">The extension identifier, unique within its package.</param>
/// <param name="ProviderName">The provider's name, as the package declares it.</param>
/// <param name="PublicFolder">The folder inside the package that holds the library.</param>
/// <param name="LibraryFile">The library's file name within that folder.</param>
public sealed record WindowsMlProviderDeclaration(
    string Id,
    string ProviderName,
    string PublicFolder,
    string LibraryFile);

/// <summary>What a Windows ML package's manifest says about itself.</summary>
/// <param name="Name">The package identity name, such as <c>MicrosoftCorporationII.WinML.AMD.NPU.EP.1.8</c>.</param>
/// <param name="Version">The package version.</param>
/// <param name="Architecture">The architecture the package was built for.</param>
/// <param name="Providers">Every execution provider the package publishes.</param>
public sealed record WindowsMlManifest(
    string Name,
    string Version,
    string Architecture,
    IReadOnlyList<WindowsMlProviderDeclaration> Providers);

/// <summary>
/// Reads what a Windows ML package declares, as a pure function of its manifest.
/// </summary>
/// <remarks>
/// <para>
/// <b>The package describes itself, so this hard-codes no vendor.</b> Each execution provider
/// package carries a <c>windows.packageExtension</c> naming the provider and the library that
/// implements it. Measured on an AMD Ryzen AI 9 HX 370: scanning every installed package's manifest
/// for that extension found exactly the three execution provider packages and nothing else, while
/// the obvious structural alternative — "a package containing <c>onnxruntime.dll</c>" — matched
/// thirty-six, including Teams, Photos and eleven copies of the Windows App SDK. Reading the
/// declaration is both simpler and correct; guessing at file names would have to be revised for
/// every vendor.
/// </para>
/// <para>
/// Split from <see cref="WindowsMlCatalog"/> so the deciding half is a function of text that can be
/// captured from a real machine and pasted back as a fixture — the same division as
/// <see cref="NpuRegistry"/> and <see cref="NpuDetection"/>, and for the same reason: the hardware
/// this must be right on is not the hardware it is developed on.
/// </para>
/// </remarks>
public static class WindowsMlPackages
{
    /// <summary>The extension category a package uses to publish an execution provider.</summary>
    /// <remarks>
    /// Matched as a prefix. A package publishing several providers numbers them
    /// (<c>…executionprovider</c>, <c>…executionprovider.2</c>, <c>…executionprovider.3</c>).
    /// </remarks>
    public const string ExecutionProviderCategory = "com.microsoft.windowsmlruntime.executionprovider";

    /// <summary>The identity name prefix of the shared Windows ML ONNX Runtime package.</summary>
    /// <remarks>
    /// A name rather than a structural test, because there is no structural test that works: the
    /// runtime package declares nothing but <c>Framework</c>, and "contains an ONNX Runtime" matched
    /// thirty-six packages on the machine this was measured on. The cost of naming it is bounded
    /// because the result is verified by loading and is reported by <c>rin probe</c>, so a name that
    /// stops matching degrades to the downloaded payload visibly rather than silently.
    /// </remarks>
    public const string SharedRuntimeNamePrefix = "WindowsWorkload.WinMLShared.";

    /// <summary>
    /// Reads a package manifest.
    /// </summary>
    /// <param name="manifestXml">The contents of the package's <c>AppxManifest.xml</c>.</param>
    /// <returns>What the manifest declares, or null when it is not a well-formed package manifest.</returns>
    /// <remarks>
    /// Elements are matched by local name rather than by namespace. The extension lives in a
    /// versioned namespace — <c>uap17</c> at the time of writing — which upstream increments as the
    /// schema grows, and binding to one would make this stop finding providers on a newer Windows
    /// while still appearing to work.
    /// </remarks>
    public static WindowsMlManifest? ParseManifest(string manifestXml)
    {
        if (string.IsNullOrWhiteSpace(manifestXml))
        {
            return null;
        }

        XDocument document;
        try
        {
            document = XDocument.Parse(manifestXml, LoadOptions.None);
        }
        catch (System.Xml.XmlException)
        {
            return null;
        }

        var root = document.Root;
        if (root is null || !string.Equals(root.Name.LocalName, "Package", StringComparison.Ordinal))
        {
            return null;
        }

        var identity = Children(root, "Identity").FirstOrDefault();
        var name = identity?.Attribute("Name")?.Value;
        if (string.IsNullOrEmpty(name))
        {
            return null;
        }

        var providers = new List<WindowsMlProviderDeclaration>();

        foreach (var extension in root.Descendants().Where(IsExecutionProviderExtension))
        {
            var properties = Children(extension, "Properties").FirstOrDefault();
            var providerName = Children(properties, "ProviderName").FirstOrDefault()?.Value?.Trim();
            var providerPath = Children(properties, "ProviderPath").FirstOrDefault()?.Value?.Trim();

            if (string.IsNullOrEmpty(providerName) || string.IsNullOrEmpty(providerPath))
            {
                continue;
            }

            providers.Add(new WindowsMlProviderDeclaration(
                extension.Attribute("Id")?.Value ?? providerName,
                providerName,
                extension.Attribute("PublicFolder")?.Value ?? string.Empty,
                providerPath));
        }

        return new WindowsMlManifest(
            name,
            identity?.Attribute("Version")?.Value ?? "unknown",
            identity?.Attribute("ProcessorArchitecture")?.Value ?? "neutral",
            providers);
    }

    /// <summary>
    /// Whether a package was built for the architecture a process runs as.
    /// </summary>
    /// <param name="manifest">The package manifest.</param>
    /// <param name="process">The architecture the process runs as.</param>
    /// <returns><see langword="true"/> when the package's libraries are loadable.</returns>
    /// <remarks>
    /// An x64 process on an ARM64 machine runs under emulation and can load only x64 libraries, so
    /// the arm64 package that drives that machine's neural processor is present and unreachable.
    /// Filtering here is what stops that being reported as a registration failure with no
    /// explanation.
    /// </remarks>
    public static bool MatchesArchitecture(WindowsMlManifest manifest, Architecture process)
    {
        ArgumentNullException.ThrowIfNull(manifest);

        if (string.Equals(manifest.Architecture, "neutral", StringComparison.OrdinalIgnoreCase))
        {
            return true;
        }

        var expected = process switch
        {
            Architecture.X64 => "x64",
            Architecture.X86 => "x86",
            Architecture.Arm64 => "arm64",
            _ => null,
        };

        return expected is not null
            && string.Equals(manifest.Architecture, expected, StringComparison.OrdinalIgnoreCase);
    }

    /// <summary>Whether a package is the shared Windows ML ONNX Runtime.</summary>
    /// <param name="manifest">The package manifest.</param>
    /// <returns><see langword="true"/> when it is.</returns>
    public static bool IsSharedRuntime(WindowsMlManifest manifest)
    {
        ArgumentNullException.ThrowIfNull(manifest);
        return manifest.Name.StartsWith(SharedRuntimeNamePrefix, StringComparison.OrdinalIgnoreCase);
    }

    private static bool IsExecutionProviderExtension(XElement element) =>
        string.Equals(element.Name.LocalName, "PackageExtension", StringComparison.Ordinal)
        && element.Attribute("Name")?.Value is { } category
        && category.StartsWith(ExecutionProviderCategory, StringComparison.Ordinal);

    private static IEnumerable<XElement> Children(XElement? parent, string localName) =>
        parent is null
            ? []
            : parent.Elements().Where(child =>
                string.Equals(child.Name.LocalName, localName, StringComparison.Ordinal));
}
