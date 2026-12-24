// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Runtime.Onnx;

namespace Rodel.Inference.Tests;

/// <summary>
/// Establishing what ONNX IR version a runtime accepts, and what a model demands.
/// </summary>
/// <remarks>
/// <para>
/// This exists because a real model failed to load for a reason nothing reported until it did.
/// Measured on an AMD Ryzen AI 9 HX 370: <c>amd/Qwen2.5-Coder-7B-Instruct_rai_1.8.0_npu_16K</c>
/// declares IR 13; the ONNX Runtime Windows ML delivers accepts at most IR 11 and refuses it; the
/// upstream 1.28.0 release accepts IR 13 and loads it, generating at roughly 9.8 tokens per second
/// on the neural processor.
/// </para>
/// <para>
/// So the runtime that carries the execution provider a model needs can be the one that will not
/// load it — and the two facts that decide it are both knowable in advance.
/// </para>
/// </remarks>
[TestClass]
public sealed class OnnxIrCeilingTests
{
    [TestMethod]
    public void Measure_ReportsTheHighestVersionAcceptedInSequence()
    {
        // A stand-in for the runtime: accepts everything up to a chosen ceiling. The search is a
        // pure function of that answer, so the real ceilings measured on this machine can be
        // asserted with no ONNX Runtime present.
        Assert.AreEqual(11, OnnxIrCeiling.Measure(AcceptsUpTo(11)));
        Assert.AreEqual(13, OnnxIrCeiling.Measure(AcceptsUpTo(13)));
    }

    [TestMethod]
    public void Measure_ReportsNothingWhenEvenTheOldestIsRefused()
    {
        // Distinct from "the ceiling is low". A runtime refusing IR 8 is a broken probe or a broken
        // runtime, not an old one, and reporting a number for it would be inventing a fact.
        Assert.IsNull(OnnxIrCeiling.Measure(_ => false));
    }

    [TestMethod]
    public void Measure_BuildsAModelTheRuntimeCanActuallyRead()
    {
        // The probe model is hand-written protobuf. If its first field were not ir_version as a
        // varint, every runtime would refuse it for the wrong reason and the ceiling would read as
        // "could not be established" on every machine.
        byte[]? offered = null;
        OnnxIrCeiling.Measure(model =>
        {
            offered ??= model;
            return false;
        });

        Assert.IsNotNull(offered);
        Assert.AreEqual(0x08, offered[0], "ModelProto field 1 (ir_version), wire type 0");
        Assert.AreEqual(8, offered[1], "the search starts at IR 8");
    }

    [TestMethod]
    public void Measure_OffersEachVersionOnceInAscendingOrder()
    {
        var seen = new List<int>();
        OnnxIrCeiling.Measure(model =>
        {
            seen.Add(model[1]);
            return model[1] < 12;
        });

        CollectionAssert.AreEqual(new[] { 8, 9, 10, 11, 12 }, seen);
    }

    [TestMethod]
    public void ReadModelVersion_ReadsWhatAModelDeclaresWithoutLoadingIt()
    {
        // The first two bytes of the real AMD model are 08 0d - field 1, value 13. Reading them
        // costs nothing and turns "the model failed to load" into a comparison that can be made
        // before a worker is started.
        var path = Path.Combine(Path.GetTempPath(), Path.GetRandomFileName() + ".onnx");

        try
        {
            File.WriteAllBytes(path, [0x08, 0x0d, 0x3a, 0xd3, 0xe2, 0x1c, 0x0a, 0x39]);
            Assert.AreEqual(13, OnnxIrCeiling.ReadModelVersion(path));
        }
        finally
        {
            File.Delete(path);
        }
    }

    [TestMethod]
    public void ReadModelVersion_ReadsAMultiByteVarint()
    {
        var path = Path.Combine(Path.GetTempPath(), Path.GetRandomFileName() + ".onnx");

        try
        {
            // 0x80 0x01 is 128 in base-128: the continuation bit must be followed, not truncated.
            File.WriteAllBytes(path, [0x08, 0x80, 0x01, 0x3a]);
            Assert.AreEqual(128, OnnxIrCeiling.ReadModelVersion(path));
        }
        finally
        {
            File.Delete(path);
        }
    }

    [TestMethod]
    public void ReadModelVersion_RefusesToGuessWhenTheFirstFieldIsNotTheVersion()
    {
        // A producer that wrote another field first is unusual but legal, and skipping past it would
        // mean reading arbitrary bytes as a version number - a wrong answer where "unknown" is
        // available and honest.
        var path = Path.Combine(Path.GetTempPath(), Path.GetRandomFileName() + ".onnx");

        try
        {
            File.WriteAllBytes(path, [0x3a, 0xd3, 0xe2, 0x1c]);
            Assert.IsNull(OnnxIrCeiling.ReadModelVersion(path));

            File.WriteAllBytes(path, []);
            Assert.IsNull(OnnxIrCeiling.ReadModelVersion(path));
        }
        finally
        {
            File.Delete(path);
        }
    }

    [TestMethod]
    public void ReadModelVersion_ReportsNothingForAFileThatIsNotThere()
    {
        Assert.IsNull(OnnxIrCeiling.ReadModelVersion(
            Path.Combine(Path.GetTempPath(), Path.GetRandomFileName() + ".onnx")));
    }

    private static Func<byte[], bool> AcceptsUpTo(int ceiling) => model => model[1] <= ceiling;
}
