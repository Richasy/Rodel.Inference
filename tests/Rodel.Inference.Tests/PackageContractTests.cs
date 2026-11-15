// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Xml.Linq;

namespace Rodel.Inference.Tests;

/// <summary>
/// Pins that every project that ships a package also declares its public API.
/// </summary>
/// <remarks>
/// <c>Directory.Build.targets</c> attaches the API analyzer on <c>IsPackable</c>, so a seventh
/// package would acquire the gate automatically — but only if somebody also creates the two text
/// files it reads. Without them the analyzer has nothing to compare against and reports nothing,
/// which is the failure mode ADR 0012 records for an integrity check that leaves no trace: a gate
/// that silently stops running looks exactly like a gate that keeps passing.
/// </remarks>
[TestClass]
public sealed class PackageContractTests
{
    [TestMethod]
    public void EveryPackableProjectDeclaresItsPublicApi()
    {
        var missing = new List<string>();

        foreach (var project in PackableProjects())
        {
            var directory = Path.GetDirectoryName(project)!;

            foreach (var file in new[] { "PublicAPI.Shipped.txt", "PublicAPI.Unshipped.txt" })
            {
                if (!File.Exists(Path.Combine(directory, file)))
                {
                    missing.Add($"{Path.GetFileName(project)} is missing {file}");
                }
            }
        }

        CollectionAssert.AreEqual(
            Array.Empty<string>(),
            missing,
            string.Join("; ", missing));
    }

    [TestMethod]
    public void TheSetOfPackagesIsWhatWasReleased()
    {
        // A new package is a new thing consumers can bind to, and a public surface this repository
        // then has to keep. Adding one deliberately is the point; adding one by setting a property
        // is not.
        string[] expected =
        [
            "Rodel.Inference.Abstractions",
            "Rodel.Inference.Core",
            "Rodel.Inference.Payloads",
            "Rodel.Inference.Runtime.AudioCpp",
            "Rodel.Inference.Runtime.LlamaCpp",
            "Rodel.Inference.Runtime.OnnxRuntimeGenAI",
            "Rodel.Inference",
        ];

        var actual = PackableProjects()
            .Select(Path.GetFileNameWithoutExtension)
            .Order(StringComparer.Ordinal)
            .ToArray();

        CollectionAssert.AreEqual(
            expected.Order(StringComparer.Ordinal).ToArray(),
            actual,
            string.Join(", ", actual));
    }

    private static IEnumerable<string> PackableProjects()
    {
        var source = Path.Combine(RepositoryRoot(), "src");

        foreach (var project in Directory.GetFiles(source, "*.csproj", SearchOption.AllDirectories))
        {
            var packable = XDocument
                .Load(project)
                .Descendants("IsPackable")
                .Select(e => e.Value)
                .FirstOrDefault();

            if (string.Equals(packable, "true", StringComparison.OrdinalIgnoreCase))
            {
                yield return project;
            }
        }
    }

    private static string RepositoryRoot()
    {
        var directory = new DirectoryInfo(AppContext.BaseDirectory);

        while (directory is not null && !File.Exists(Path.Combine(directory.FullName, "Rodel.Inference.slnx")))
        {
            directory = directory.Parent;
        }

        Assert.IsNotNull(directory, "the repository root was not found above the test binaries");
        return directory.FullName;
    }
}
