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

    [TestMethod]
    public void PackableProjectsConfigurePackageIconAndSdkReadme()
    {
        var root = RepositoryRoot();
        var targets = XDocument.Load(Path.Combine(root, "Directory.Build.targets"));

        Assert.AreEqual(
            "icon.png",
            targets.Descendants("PackageIcon").Select(e => e.Value).FirstOrDefault());
        Assert.AreEqual(
            "README.md",
            targets.Descendants("PackageReadmeFile").Select(e => e.Value).FirstOrDefault());

        var packedIncludes = targets
            .Descendants("None")
            .Where(e => string.Equals(e.Attribute("Pack")?.Value, "true", StringComparison.OrdinalIgnoreCase))
            .Select(e => e.Attribute("Include")?.Value ?? string.Empty)
            .ToArray();

        foreach (var expectedAsset in new[] { "build/nuget/icon.png", "build/nuget/README.md", "build/nuget/README.zh-CN.md" })
        {
            Assert.IsTrue(
                packedIncludes.Any(include => include.EndsWith(expectedAsset, StringComparison.OrdinalIgnoreCase)),
                $"Directory.Build.targets must pack '{expectedAsset}'.");
        }

        var iconPath = Path.Combine(root, "build", "nuget", "icon.png");
        Assert.IsTrue(File.Exists(iconPath), "Missing NuGet icon at build/nuget/icon.png.");
        var iconLength = new FileInfo(iconPath).Length;
        Assert.IsTrue(iconLength is > 0 and < 1_048_576, $"NuGet icon size {iconLength} must be between 1 byte and 1 MB.");

        foreach (var readme in new[] { "README.md", "README.zh-CN.md" })
        {
            var readmePath = Path.Combine(root, "build", "nuget", readme);
            Assert.IsTrue(File.Exists(readmePath), $"Missing NuGet readme at build/nuget/{readme}.");
            var content = File.ReadAllText(readmePath);
            StringAssert.Contains(content, "InferenceEngine.CreateAsync");
            Assert.IsFalse(content.Contains("<div align=", StringComparison.Ordinal), $"NuGet {readme} should stay pure Markdown without raw HTML header wrappers.");
        }
    }

    [TestMethod]
    public void ProjectDependencyGraphRespectsLayerBoundaries()
    {
        var graph = LoadSourceProjectGraph();
        var violations = FindProjectGraphViolations(graph);

        CollectionAssert.AreEqual(
            Array.Empty<string>(),
            violations.ToArray(),
            string.Join(Environment.NewLine, violations));
    }

    [TestMethod]
    public void ProjectDependencyGraphValidatorRejectsForbiddenReferences()
    {
        var graph = new Dictionary<string, ProjectGraphNode>(StringComparer.Ordinal)
        {
            ["Rodel.Inference.Abstractions"] = new("Rodel.Inference.Abstractions", IsPackable: true, []),
            ["Rodel.Inference.Payloads"] = new("Rodel.Inference.Payloads", IsPackable: true, ["Rodel.Inference.Abstractions"]),
            ["Rodel.Inference.Core"] = new("Rodel.Inference.Core", IsPackable: true, ["Rodel.Inference.Abstractions", "Rodel.Inference.Runtime.AudioCpp"]),
            ["Rodel.Inference.Runtime.LlamaCpp"] = new("Rodel.Inference.Runtime.LlamaCpp", IsPackable: true, ["Rodel.Inference.Abstractions", "Rodel.Inference.Payloads", "Rodel.Inference.Core"]),
            ["Rodel.Inference.Runtime.OnnxRuntimeGenAI"] = new("Rodel.Inference.Runtime.OnnxRuntimeGenAI", IsPackable: true, ["Rodel.Inference.Abstractions", "Rodel.Inference.Payloads", "Rodel.Inference.Runtime.LlamaCpp"]),
            ["Rodel.Inference.Runtime.AudioCpp"] = new("Rodel.Inference.Runtime.AudioCpp", IsPackable: true, ["Rodel.Inference.Abstractions", "Rodel.Inference.Payloads"]),
            ["Rodel.Inference.Markdown"] = new("Rodel.Inference.Markdown", IsPackable: false, []),
            ["Rodel.Inference"] = new("Rodel.Inference", IsPackable: true, ["Rodel.Inference.Abstractions", "Rodel.Inference.Core", "Rodel.Inference.Markdown"]),
        };

        var violations = FindProjectGraphViolations(graph);

        AssertViolationNamingBoth(violations, "Rodel.Inference.Runtime.LlamaCpp", "Rodel.Inference.Core");
        AssertViolationNamingBoth(violations, "Rodel.Inference.Runtime.OnnxRuntimeGenAI", "Rodel.Inference.Runtime.LlamaCpp");
        AssertViolationNamingBoth(violations, "Rodel.Inference", "Rodel.Inference.Markdown");
        AssertViolationNamingBoth(violations, "Rodel.Inference.Payloads", "Rodel.Inference.Abstractions");
        AssertViolationNamingBoth(violations, "Rodel.Inference.Core", "Rodel.Inference.Runtime.AudioCpp");
    }

    internal sealed record ProjectGraphNode(
        string Name,
        bool IsPackable,
        IReadOnlyList<string> ProjectReferences);

    internal static IReadOnlyList<string> FindProjectGraphViolations(
        IReadOnlyDictionary<string, ProjectGraphNode> graph)
    {
        const string runtimePrefix = "Rodel.Inference.Runtime.";
        var violations = new List<string>();

        foreach (var node in graph.Values.OrderBy(item => item.Name, StringComparer.Ordinal))
        {
            foreach (var targetName in node.ProjectReferences)
            {
                if (graph.TryGetValue(targetName, out var target)
                    && node.IsPackable
                    && !target.IsPackable)
                {
                    violations.Add(
                        $"Packable project '{node.Name}' must not reference non-packable project '{target.Name}'.");
                }

                if (string.Equals(node.Name, "Rodel.Inference.Abstractions", StringComparison.Ordinal))
                {
                    violations.Add(
                        $"BCL-only project '{node.Name}' must not reference '{targetName}'.");
                }

                if (string.Equals(node.Name, "Rodel.Inference.Payloads", StringComparison.Ordinal))
                {
                    violations.Add(
                        $"BCL-only project '{node.Name}' must not reference '{targetName}'.");
                }

                if (string.Equals(node.Name, "Rodel.Inference.Core", StringComparison.Ordinal)
                    && (targetName.StartsWith(runtimePrefix, StringComparison.Ordinal)
                        || string.Equals(targetName, "Rodel.Inference", StringComparison.Ordinal)))
                {
                    violations.Add(
                        $"Core project '{node.Name}' must not reference concrete backend or facade '{targetName}'.");
                }

                if (node.Name.StartsWith(runtimePrefix, StringComparison.Ordinal))
                {
                    if (string.Equals(targetName, "Rodel.Inference.Core", StringComparison.Ordinal))
                    {
                        violations.Add(
                            $"Runtime project '{node.Name}' must not reference '{targetName}'.");
                    }
                    else if (targetName.StartsWith(runtimePrefix, StringComparison.Ordinal))
                    {
                        violations.Add(
                            $"Runtime project '{node.Name}' must not reference sibling runtime '{targetName}'.");
                    }
                    else if (!string.Equals(targetName, "Rodel.Inference.Abstractions", StringComparison.Ordinal)
                        && !string.Equals(targetName, "Rodel.Inference.Payloads", StringComparison.Ordinal))
                    {
                        violations.Add(
                            $"Runtime project '{node.Name}' may reference only Abstractions and Payloads, not '{targetName}'.");
                    }
                }
            }
        }

        return violations;
    }

    private static void AssertViolationNamingBoth(
        IReadOnlyList<string> violations,
        string sourceProject,
        string targetProject)
    {
        var matched = violations.Any(message =>
            message.Contains(sourceProject, StringComparison.Ordinal)
            && message.Contains(targetProject, StringComparison.Ordinal));

        Assert.IsTrue(
            matched,
            $"Expected a violation naming both '{sourceProject}' and '{targetProject}'. Actual:{Environment.NewLine}"
            + string.Join(Environment.NewLine, violations));
    }

    private static Dictionary<string, ProjectGraphNode> LoadSourceProjectGraph()
    {
        var source = Path.Combine(RepositoryRoot(), "src");
        var nodes = new Dictionary<string, ProjectGraphNode>(StringComparer.Ordinal);

        foreach (var projectPath in Directory.GetFiles(source, "*.csproj", SearchOption.AllDirectories))
        {
            var document = XDocument.Load(projectPath);
            var name = Path.GetFileNameWithoutExtension(projectPath);
            var isPackable = string.Equals(
                document.Descendants("IsPackable").Select(e => e.Value).FirstOrDefault(),
                "true",
                StringComparison.OrdinalIgnoreCase);

            var references = document
                .Descendants("ProjectReference")
                .Select(e => e.Attribute("Include")?.Value)
                .Where(include => !string.IsNullOrWhiteSpace(include))
                .Select(include => Path.GetFileNameWithoutExtension(include!.Replace('\\', Path.DirectorySeparatorChar)))
                .ToList();

            nodes[name] = new ProjectGraphNode(name, isPackable, references);
        }

        return nodes;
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
