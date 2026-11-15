// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;

namespace Rodel.Inference.Tests;

/// <summary>
/// Path resolution is tested against the failure modes reported upstream, since those are the ones
/// real users hit rather than the ones that seem likely from the code.
/// </summary>
[TestClass]
public sealed class StorePathsTests
{
    private string _root = null!;

    [TestInitialize]
    public void Initialize() =>
        _root = Path.Combine(Path.GetTempPath(), "rodel-inference-path-tests", Guid.NewGuid().ToString("N"));

    [TestCleanup]
    public void Cleanup()
    {
        if (Directory.Exists(_root))
        {
            Directory.Delete(_root, recursive: true);
        }
    }

    private static Func<string, string?> Env(params (string Key, string Value)[] entries)
    {
        var map = entries.ToDictionary(e => e.Key, e => e.Value, StringComparer.Ordinal);
        return key => map.GetValueOrDefault(key);
    }

    [TestMethod]
    public void DefaultsToLocalApplicationData()
    {
        var paths = StorePaths.Resolve(environment: Env());

        Assert.AreEqual(PathOrigin.Default, paths.Models.Origin);
        StringAssert.Contains(paths.Models.Path, "Rodel.Inference");
    }

    [TestMethod]
    public void CommandLineBeatsEverythingElse()
    {
        var paths = StorePaths.Resolve(
            modelsOverride: Path.Combine(_root, "cli"),
            configuration: new StoreConfiguration { ModelsPath = Path.Combine(_root, "config") },
            environment: Env(("RODEL_INFERENCE_MODELS", Path.Combine(_root, "env"))));

        Assert.AreEqual(PathOrigin.CommandLine, paths.Models.Origin);
        StringAssert.EndsWith(paths.Models.Path, "cli");
    }

    [TestMethod]
    public void EnvironmentBeatsTheConfigFile()
    {
        var paths = StorePaths.Resolve(
            configuration: new StoreConfiguration { ModelsPath = Path.Combine(_root, "config") },
            environment: Env(("RODEL_INFERENCE_MODELS", Path.Combine(_root, "env"))));

        Assert.AreEqual(PathOrigin.Environment, paths.Models.Origin);
        StringAssert.EndsWith(paths.Models.Path, "env");
    }

    [TestMethod]
    public void TheConfigFileBeatsTheDefault()
    {
        // The config file is what survives a service context, where the daemon runs as another
        // account and never sees the environment the user exported into — ollama #1560, #9877 and
        // llama.cpp #20952 are all this failure.
        var paths = StorePaths.Resolve(
            configuration: new StoreConfiguration { ModelsPath = Path.Combine(_root, "config") },
            environment: Env());

        Assert.AreEqual(PathOrigin.ConfigurationFile, paths.Models.Origin);
        StringAssert.EndsWith(paths.Models.Path, "config");
    }

    /// <summary>
    /// Every ordered pair of layers, not just adjacent ones.
    /// </summary>
    /// <remarks>
    /// An earlier revision compared each layer only against the one below it, and the single pair
    /// left untested was exactly where the implementation disagreed with what the CLI printed.
    /// Enumerating the full matrix is what makes that class of bug impossible to reintroduce, and it
    /// stays enumerated even though removing the "home" variable shrank the matrix.
    /// </remarks>
    [TestMethod]
    [DataRow("cli", "cli+env")]
    [DataRow("cli", "cli+config")]
    [DataRow("env", "env+config")]
    [DataRow("cli", "all")]
    public void HigherLayersWinOverEveryLowerLayer(string expected, string combination)
    {
        var configuration = combination.Contains("config", StringComparison.Ordinal) || combination == "all"
            ? new StoreConfiguration { ModelsPath = Path.Combine(_root, "config") }
            : null;

        var variables = new List<(string, string)>();
        if (combination.Contains("env", StringComparison.Ordinal) || combination == "all")
        {
            variables.Add(("RODEL_INFERENCE_MODELS", Path.Combine(_root, "env")));
        }

        var cli = combination.Contains("cli", StringComparison.Ordinal) || combination == "all"
            ? Path.Combine(_root, "cli")
            : null;

        var paths = StorePaths.Resolve(cli, configuration: configuration, environment: Env([.. variables]));

        StringAssert.EndsWith(paths.Models.Path, expected);
    }

    [TestMethod]
    public void ThereIsNoEnvironmentVariableThatMovesBothPaths()
    {
        // The variable that did this was removed: it bought nothing over setting both, and being a
        // root rather than a path is what let it rank below the config file while the CLI said
        // otherwise. An unrecognised variable must now be inert rather than quietly special.
        var paths = StorePaths.Resolve(environment: Env(("RODEL_INFERENCE_HOME", _root)));

        Assert.AreEqual(PathOrigin.Default, paths.Models.Origin);
        Assert.AreEqual(PathOrigin.Default, paths.Runtimes.Origin);
    }

    [TestMethod]
    public void ExpandHome_ProducesTwoConcretePaths()
    {
        // "Move everything" survives as a write-time convenience, so nothing general reaches
        // resolution to disagree with anything specific.
        var expanded = StorePaths.ExpandHome(Path.Combine(_root, "ai"));

        Assert.AreEqual(Path.Combine(_root, "ai", "models"), expanded.ModelsPath);

        // The runtimes root, not a backend's own directory: a second backend takes a second
        // subdirectory of it rather than a second configurable location.
        Assert.AreEqual(Path.Combine(_root, "ai", "runtimes"), expanded.RuntimesPath);
    }

    [TestMethod]
    public void BackendPayloadPaths_AreSubdirectoriesOfTheRuntimesRoot()
    {
        // Composed in one place so no call site can disagree, and arranged so that the default
        // resolves to the directory llama.cpp payloads have always used - an existing installation
        // is found unchanged rather than silently re-downloaded.
        var paths = StorePaths.Resolve(runtimesOverride: Path.Combine(_root, "rt"));

        Assert.AreEqual(Path.Combine(_root, "rt", "llama"), paths.LlamaCppPayloads);
        Assert.AreEqual(Path.Combine(_root, "rt", "onnx"), paths.OnnxPayloads);
        Assert.AreEqual(Path.Combine(_root, "rt", "audio.cpp"), paths.AudioCppPayloads);
    }

    [TestMethod]
    public void ExpandHome_MakesTheRootAbsolute()
    {
        var expanded = StorePaths.ExpandHome("relative-root");

        Assert.IsTrue(Path.IsPathFullyQualified(expanded.ModelsPath!));
    }

    [TestMethod]
    public void OneLayerCanSplitAcrossSources()
    {
        // A partially filled config file must not drag the unset path down with it.
        var paths = StorePaths.Resolve(
            configuration: new StoreConfiguration { RuntimesPath = Path.Combine(_root, "fast") },
            environment: Env(("RODEL_INFERENCE_MODELS", Path.Combine(_root, "big"))));

        Assert.AreEqual(PathOrigin.Environment, paths.Models.Origin);
        Assert.AreEqual(PathOrigin.ConfigurationFile, paths.Runtimes.Origin);
    }

    [TestMethod]
    public void ThePrintedPrecedenceMatchesTheImplementation()
    {
        // Pins the exact ordering the CLI advertises, so the two cannot drift apart again.
        var configuration = new StoreConfiguration { ModelsPath = Path.Combine(_root, "config") };

        string Resolve(params (string, string)[] variables) =>
            StorePaths.Resolve(
                variables.Any(v => v.Item1 == "cli") ? Path.Combine(_root, "cli") : null,
                configuration: configuration,
                environment: Env([.. variables.Where(v => v.Item1 != "cli")])).Models.Source;

        Assert.AreEqual("--models-dir", Resolve(("cli", string.Empty)));
        Assert.AreEqual("RODEL_INFERENCE_MODELS", Resolve(("RODEL_INFERENCE_MODELS", Path.Combine(_root, "m"))));
        Assert.AreEqual("config.json", Resolve());
    }

    [TestMethod]
    public void ModelsAndRuntimesResolveIndependently()
    {
        // They have opposite characteristics: models are tens of gigabytes of cold data that belong
        // on a large disk, payloads are tens of megabytes read on every launch.
        var paths = StorePaths.Resolve(
            environment: Env(
                ("RODEL_INFERENCE_MODELS", Path.Combine(_root, "big-disk")),
                ("RODEL_INFERENCE_RUNTIMES", Path.Combine(_root, "fast-disk"))));

        StringAssert.EndsWith(paths.Models.Path, "big-disk");
        StringAssert.EndsWith(paths.Runtimes.Path, "fast-disk");
    }

    [TestMethod]
    public void EverySettingReportsWhereItCameFrom()
    {
        // ollama #14347 is titled "How is one supposed to change models directory now?" — a user
        // who did everything right with no way to see why it had no effect.
        var paths = StorePaths.Resolve(environment: Env(("RODEL_INFERENCE_MODELS", Path.Combine(_root, "m"))));

        StringAssert.Contains(paths.Models.ToString(), "RODEL_INFERENCE_MODELS");
        Assert.AreEqual("RODEL_INFERENCE_MODELS", paths.Models.Source);
    }

    [TestMethod]
    public void ADefaultPathDoesNotClaimASource()
    {
        Assert.IsFalse(StorePaths.Resolve(environment: Env()).Models.ToString().Contains("from", StringComparison.Ordinal));
    }

    [TestMethod]
    public void RelativePathsBecomeAbsolute()
    {
        // A relative path resolved lazily would mean the store moves with the working directory.
        var paths = StorePaths.Resolve(modelsOverride: "models", environment: Env());

        Assert.IsTrue(Path.IsPathFullyQualified(paths.Models.Path));
    }

    [TestMethod]
    public void BlankValuesAreIgnoredRatherThanUsed()
    {
        var paths = StorePaths.Resolve(
            modelsOverride: "   ",
            environment: Env(("RODEL_INFERENCE_MODELS", string.Empty)));

        Assert.AreEqual(PathOrigin.Default, paths.Models.Origin);
    }

    [TestMethod]
    public void CheckWritable_AcceptsAUsableDirectory()
    {
        Assert.IsNull(StorePaths.CheckWritable(Path.Combine(_root, "usable")));
    }

    [TestMethod]
    public void CheckWritable_CreatesTheDirectoryItChecks()
    {
        var path = Path.Combine(_root, "created");

        StorePaths.CheckWritable(path);

        Assert.IsTrue(Directory.Exists(path));
    }

    [TestMethod]
    public void CheckWritable_RejectsAPathBlockedByAFile()
    {
        // The service-context case: the path exists but cannot be used. ollama #2147 shows this
        // crash-looping a daemon, restart counter at 151.
        Directory.CreateDirectory(_root);
        var blocker = Path.Combine(_root, "blocker");
        File.WriteAllText(blocker, "not a directory");

        Assert.IsNotNull(StorePaths.CheckWritable(blocker));
    }

    [TestMethod]
    public void CheckNativeSafety_AcceptsAnAsciiPath()
    {
        Assert.IsNull(StorePaths.CheckNativeSafety(@"D:\ai\models"));
    }

    /// <summary>
    /// The check a daemon needs. It serves what is already in the store and never pulls into it, so
    /// demanding writability is a different question — and one a correctly configured
    /// least-privilege service account, granted read and deliberately nothing more, fails.
    /// </summary>
    [TestMethod]
    public void CheckReadable_AcceptsAnExistingDirectory()
    {
        var path = Path.Combine(_root, "models");
        Directory.CreateDirectory(path);

        Assert.IsNull(StorePaths.CheckReadable(path));
    }

    [TestMethod]
    public void CheckReadable_RejectsAMissingDirectory()
    {
        var problem = StorePaths.CheckReadable(Path.Combine(_root, "absent"));

        Assert.IsNotNull(problem);
        StringAssert.Contains(problem, "does not exist");
    }

    /// <summary>
    /// Readable is not the same as writable, and a daemon must not be refused for lacking a
    /// permission it never uses. This is the failure that stopped the Windows service starting:
    /// the account had read on the store, the writability probe failed, and the process exited
    /// before it could tell the Service Control Manager it had started.
    /// </summary>
    [TestMethod]
    public void CheckReadable_AcceptsADirectoryThatIsNotWritable()
    {
        var path = Path.Combine(_root, "readonly");
        Directory.CreateDirectory(path);
        File.WriteAllText(Path.Combine(path, "model.gguf"), "weights");

        var directory = new DirectoryInfo(path) { Attributes = FileAttributes.ReadOnly };
        try
        {
            Assert.IsNull(StorePaths.CheckReadable(path));
        }
        finally
        {
            directory.Attributes = FileAttributes.Directory;
        }
    }

    [TestMethod]
    [DataRow(@"D:\模型\models")]
    [DataRow(@"C:\Users\Müller\models")]
    [DataRow(@"D:\モデル")]
    public void CheckNativeSafety_FlagsNonAsciiPaths(string path)
    {
        // ollama #5329: multimodal models fail to load when the path contains unicode characters on
        // Windows. Flagged rather than rejected — the failure is real but not certain.
        var risk = StorePaths.CheckNativeSafety(path);

        Assert.IsNotNull(risk);
        StringAssert.Contains(risk, "non-ASCII");
    }

    [TestMethod]
    public async Task ConfigurationRoundTrips()
    {
        var path = Path.Combine(_root, "config.json");
        var configuration = new StoreConfiguration
        {
            ModelsPath = @"D:\ai\models",
            RuntimesPath = @"C:\fast\runtimes",
        };

        await StorePaths.SaveConfigurationAsync(configuration, path);
        var read = await StorePaths.LoadConfigurationAsync(path);

        Assert.IsNotNull(read);
        Assert.AreEqual(@"D:\ai\models", read.ModelsPath);
        Assert.AreEqual(@"C:\fast\runtimes", read.RuntimesPath);
    }

    [TestMethod]
    public async Task LoadConfiguration_ReturnsNullForAnAbsentFile()
    {
        Assert.IsNull(await StorePaths.LoadConfigurationAsync(Path.Combine(_root, "missing.json")));
    }

    [TestMethod]
    public async Task LoadConfiguration_FallsBackRatherThanThrowingOnMalformedJson()
    {
        // Refusing to start because of a stray comma is a worse outcome than using defaults.
        Directory.CreateDirectory(_root);
        var path = Path.Combine(_root, "broken.json");
        await File.WriteAllTextAsync(path, "{ this is not json");

        Assert.IsNull(await StorePaths.LoadConfigurationAsync(path));
    }
}
