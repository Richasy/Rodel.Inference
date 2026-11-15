// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Runtime.Onnx;

namespace Rodel.Inference.Tests;

[TestClass]
public sealed class OnnxGenAiWorkerLocatorTests
{
    private string _root = null!;

    [TestInitialize]
    public void Initialize()
    {
        _root = Path.Combine(Path.GetTempPath(), "rin-worker-locator-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(_root);
    }

    [TestCleanup]
    public void Cleanup()
    {
        if (Directory.Exists(_root))
        {
            Directory.Delete(_root, recursive: true);
        }
    }

    [TestMethod]
    public void ExecutableFileName_DerivesFromTheStableUnprefixedName() =>
        Assert.IsTrue(
            OnnxGenAiWorkerLocator.ExecutableFileName.StartsWith(OnnxGenAiWorkerLocator.ExecutableName, StringComparison.Ordinal),
            $"'{OnnxGenAiWorkerLocator.ExecutableFileName}' should derive from '{OnnxGenAiWorkerLocator.ExecutableName}'.");

    [TestMethod]
    public void FindIn_ReturnsTheWorkerWhenItIsPresent()
    {
        var worker = Path.Combine(_root, OnnxGenAiWorkerLocator.ExecutableFileName);
        File.WriteAllText(worker, "x");

        Assert.AreEqual(worker, OnnxGenAiWorkerLocator.FindIn([_root]));
    }

    [TestMethod]
    public void FindIn_ReturnsNullWhenTheWorkerIsAbsent() =>
        Assert.IsNull(OnnxGenAiWorkerLocator.FindIn([_root]));

    [TestMethod]
    public void FindIn_SearchesInOrderAndTakesTheFirst()
    {
        var second = Path.Combine(_root, "second");
        Directory.CreateDirectory(second);
        File.WriteAllText(Path.Combine(second, OnnxGenAiWorkerLocator.ExecutableFileName), "x");

        // The first directory has no worker; the second does. The order is honoured.
        Assert.AreEqual(
            Path.Combine(second, OnnxGenAiWorkerLocator.ExecutableFileName),
            OnnxGenAiWorkerLocator.FindIn([_root, second]));
    }

    [TestMethod]
    public void ResolveConsumerLaunch_NeverThrowsAndNamesTheExecutable()
    {
        // An Embedded consumer builds this at session construction, before any ONNX model is loaded,
        // so it must not throw when the worker is absent — it points at where the worker is expected,
        // and a missing one fails only at launch, naming the file.
        var launch = OnnxGenAiWorkerLocator.ResolveConsumerLaunch();

        StringAssert.Contains(launch.FileName, OnnxGenAiWorkerLocator.ExecutableName);
        Assert.AreEqual(0, launch.ArgumentPrefix.Count, "the standalone worker takes no argument prefix.");
    }
}
