// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Runtime.Onnx;
using System.Runtime.InteropServices;

namespace Rodel.Inference.Tests;

[TestClass]
public sealed class OnnxGenAiProviderPolicyTests
{
    private static readonly IReadOnlyList<OnnxGenAiPayloadTuple> All =
    [
        new(OnnxGenAiVariant.Cuda13),
        new(OnnxGenAiVariant.Cuda12),
        new(OnnxGenAiVariant.Cpu),
    ];

    [TestMethod]
    [DataRow(null, OnnxProviderFamily.Cpu)]
    [DataRow("", OnnxProviderFamily.Cpu)]
    [DataRow("cpu", OnnxProviderFamily.Cpu)]
    [DataRow("CUDA", OnnxProviderFamily.Cuda)]
    [DataRow("cuda", OnnxProviderFamily.Cuda)]
    [DataRow("dml", OnnxProviderFamily.Unsupported)]
    [DataRow("qnn", OnnxProviderFamily.Unsupported)]
    [DataRow("VitisAI", OnnxProviderFamily.Unsupported)]
    [DataRow("OpenVINO", OnnxProviderFamily.Unsupported)]
    public void Classify_MapsTheProviderToItsFamily(string? provider, OnnxProviderFamily expected) =>
        Assert.AreEqual(expected, OnnxGenAiProviderPolicy.Classify(provider));

    [TestMethod]
    public void Filter_ACudaModelUsesTheCudaTuplesAndNeverTheCpu()
    {
        var (candidates, refusal) = OnnxGenAiProviderPolicy.Filter("cuda", All);

        Assert.IsNull(refusal);
        CollectionAssert.AreEqual(new[] { "win-x64-cuda13", "win-x64-cuda12" }, candidates.Select(t => t.Id).ToArray());
    }

    [TestMethod]
    public void Filter_ACpuModelUsesTheCpuTupleOnly()
    {
        var (candidates, refusal) = OnnxGenAiProviderPolicy.Filter(null, All);

        Assert.IsNull(refusal);
        CollectionAssert.AreEqual(new[] { "win-x64-cpu" }, candidates.Select(t => t.Id).ToArray());
    }

    [TestMethod]
    public void Filter_AnNpuModelIsRefusedWithNoCandidates()
    {
        var (candidates, refusal) = OnnxGenAiProviderPolicy.Filter("qnn", All);

        Assert.AreEqual(0, candidates.Count);
        Assert.IsNotNull(refusal);
        StringAssert.Contains(refusal, "Qualcomm Hexagon NPU");
        StringAssert.Contains(refusal, "does not support");
    }

    [TestMethod]
    public void DescribeUnsupported_NamesTheHardwareThatNeedsValidation()
    {
        StringAssert.Contains(OnnxGenAiProviderPolicy.DescribeUnsupported("VitisAI"), "AMD Ryzen AI NPU");
        StringAssert.Contains(OnnxGenAiProviderPolicy.DescribeUnsupported("dml"), "DirectML");
        StringAssert.Contains(OnnxGenAiProviderPolicy.DescribeUnsupported("OpenVINO"), "Intel NPU");
    }

    [TestMethod]
    public void SelectCandidates_ResolvesForTheArchitecture()
    {
        var (candidates, refusal) = OnnxGenAiProviderPolicy.SelectCandidates("cuda", Architecture.X64);

        Assert.IsNull(refusal);
        Assert.IsTrue(candidates.All(t => t.IsAccelerated));
    }
}
