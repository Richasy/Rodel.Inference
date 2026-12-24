// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Runtime.Onnx;
using System.Runtime.InteropServices;

namespace Rodel.Inference.Tests;

/// <summary>
/// The version-locked ONNX Runtime GenAI payload tuple, its candidate order, and worker launch
/// argument construction.
/// </summary>
/// <remarks>
/// Asset names are pinned against what <c>microsoft/onnxruntime</c> v1.28.0 and
/// <c>microsoft/onnxruntime-genai</c> v0.15.0 actually publish, read from the release API. Composing
/// a name that does not exist fails at download time with a message about a missing asset, which
/// reads as an upstream change rather than a spelling mistake here.
/// </remarks>
[TestClass]
public sealed class OnnxGenAiPayloadTests
{
    [TestMethod]
    public void Tuple_LocksBothVersionsTogether()
    {
        // The generation library and the runtime it calls are one decision, released in lockstep.
        // Asserted through the computed asset names so the two locked versions cannot drift apart
        // without a rendered name changing.
        var cpu = new OnnxGenAiPayloadTuple(OnnxGenAiVariant.Cpu);
        StringAssert.Contains(cpu.OnnxRuntimeAsset, OnnxGenAiPayloadTuple.OnnxRuntimeVersion, StringComparison.Ordinal);
        StringAssert.Contains(cpu.GenAiAsset, OnnxGenAiPayloadTuple.GenAiVersion, StringComparison.Ordinal);

        // Both CUDA flavours carry the same locked GenAI version.
        Assert.AreEqual(
            new OnnxGenAiPayloadTuple(OnnxGenAiVariant.Cuda12).GenAiAsset,
            new OnnxGenAiPayloadTuple(OnnxGenAiVariant.Cuda13).GenAiAsset);
    }

    [TestMethod]
    public void Tuple_NamesTheAssetsUpstreamPublishes()
    {
        var cuda13 = new OnnxGenAiPayloadTuple(OnnxGenAiVariant.Cuda13);
        Assert.AreEqual("onnxruntime-win-x64-gpu_cuda13-1.28.0.zip", cuda13.OnnxRuntimeAsset);
        Assert.AreEqual("onnxruntime-genai-0.15.0-win-x64-cuda.zip", cuda13.GenAiAsset);
        Assert.AreEqual("cuda", cuda13.ProviderKey);
        Assert.IsTrue(cuda13.IsAccelerated);

        var cuda12 = new OnnxGenAiPayloadTuple(OnnxGenAiVariant.Cuda12);
        Assert.AreEqual("onnxruntime-win-x64-gpu_cuda12-1.28.0.zip", cuda12.OnnxRuntimeAsset);
        // Both CUDA flavours install the same GenAI CUDA archive - the toolkit difference is in the
        // ONNX Runtime archive alone.
        Assert.AreEqual("onnxruntime-genai-0.15.0-win-x64-cuda.zip", cuda12.GenAiAsset);
        Assert.AreEqual("cuda", cuda12.ProviderKey);

        var cpu = new OnnxGenAiPayloadTuple(OnnxGenAiVariant.Cpu);
        Assert.AreEqual("onnxruntime-win-x64-1.28.0.zip", cpu.OnnxRuntimeAsset);
        Assert.AreEqual("onnxruntime-genai-0.15.0-win-x64.zip", cpu.GenAiAsset);
        Assert.IsNull(cpu.ProviderKey);
        Assert.IsFalse(cpu.IsAccelerated);
    }

    [TestMethod]
    public void Resolve_OffersCuda13ThenCuda12ThenCpu()
    {
        // Both CUDA flavours are offered because which one a machine can run is not knowable without
        // loading it: an RTX 4090 with a UMD of 13.3 but a 12.9 toolkit runs CUDA 12 and not 13.
        var candidates = OnnxGenAiPayloadResolver.Resolve(Architecture.X64);

        CollectionAssert.AreEqual(
            new[] { "win-x64-cuda13", "win-x64-cuda12", "win-x64-cpu" },
            candidates.Select(tuple => tuple.Id).ToArray());

        Assert.IsFalse(candidates[^1].IsAccelerated, "the last candidate must be the CPU build.");
    }

    [TestMethod]
    public void Resolve_RefusesNonX64ForThisCudaFirstSlice()
    {
        Assert.ThrowsExactly<PlatformNotSupportedException>(
            () => OnnxGenAiPayloadResolver.Resolve(Architecture.Arm64));
    }

    [TestMethod]
    public void GetInstallDirectory_IsPrefixedSoTheProbeStoreIgnoresIt()
    {
        var store = new OnnxGenAiPayloadStore(Http(), Path.Combine(Path.GetTempPath(), "rin-onnxgenai-test"));
        var directory = Path.GetFileName(store.GetInstallDirectory(new OnnxGenAiPayloadTuple(OnnxGenAiVariant.Cuda13)));

        // The probe store parses "onnxruntime-<version>-..."; a "onnxgenai-" prefix is skipped by it,
        // which is what keeps rin probe --install unaffected.
        StringAssert.StartsWith(directory, "onnxgenai-", StringComparison.Ordinal);
        StringAssert.Contains(directory, "1.28.0", StringComparison.Ordinal);
        StringAssert.Contains(directory, "0.15.0", StringComparison.Ordinal);
        StringAssert.Contains(directory, "win-x64-cuda13", StringComparison.Ordinal);
        Assert.IsFalse(directory.StartsWith("onnxruntime-", StringComparison.Ordinal));
    }

    [TestMethod]
    public void FindComplete_DiscoversByContentsNotByName()
    {
        // Upstream's GenAI archive extracts to a directory whose name does not always match the
        // asset (the -winml asset lands in a -cuda directory), so the native directories are found
        // by locating the library files, not by composing a path from the asset name.
        var root = Path.Combine(Path.GetTempPath(), "rin-onnxgenai-natives-" + Guid.NewGuid().ToString("N"));
        try
        {
            var ortLib = Path.Combine(root, "onnxruntime-win-x64-1.28.0", "lib");
            var genaiLib = Path.Combine(root, "onnxruntime-genai-0.15.0-win-x64", "lib");
            Directory.CreateDirectory(ortLib);
            Directory.CreateDirectory(genaiLib);
            File.WriteAllText(Path.Combine(ortLib, "onnxruntime.dll"), "x");
            File.WriteAllText(Path.Combine(genaiLib, "onnxruntime-genai.dll"), "x");
            // A header and a pdb that must not influence the runtime directories chosen.
            File.WriteAllText(Path.Combine(genaiLib, "ort_genai.h"), "x");
            File.WriteAllText(Path.Combine(ortLib, "onnxruntime.pdb"), "x");

            // A CPU tuple needs only the two generic libraries, and both are present.
            var natives = OnnxGenAiPayloadStore.FindComplete(root, new OnnxGenAiPayloadTuple(OnnxGenAiVariant.Cpu));

            Assert.IsNotNull(natives);
            Assert.AreEqual(2, natives.Count);
            CollectionAssert.Contains(natives.ToArray(), ortLib);
            CollectionAssert.Contains(natives.ToArray(), genaiLib);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [TestMethod]
    public void FindComplete_IsNullWhenAGenericLibraryIsMissing()
    {
        var root = Path.Combine(Path.GetTempPath(), "rin-onnxgenai-partial-" + Guid.NewGuid().ToString("N"));
        try
        {
            var lib = Path.Combine(root, "lib");
            Directory.CreateDirectory(lib);
            // Only the ONNX Runtime library, not the generation library.
            File.WriteAllText(Path.Combine(lib, "onnxruntime.dll"), "x");

            Assert.IsNull(OnnxGenAiPayloadStore.FindComplete(root, new OnnxGenAiPayloadTuple(OnnxGenAiVariant.Cpu)));
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [TestMethod]
    public void FindComplete_RejectsAnAcceleratedTupleMissingItsCudaProvider()
    {
        var root = Path.Combine(Path.GetTempPath(), "rin-onnxgenai-nocuda-" + Guid.NewGuid().ToString("N"));
        try
        {
            var ortLib = Path.Combine(root, "ort", "lib");
            var genaiLib = Path.Combine(root, "genai", "lib");
            Directory.CreateDirectory(ortLib);
            Directory.CreateDirectory(genaiLib);
            File.WriteAllText(Path.Combine(ortLib, "onnxruntime.dll"), "x");
            File.WriteAllText(Path.Combine(genaiLib, "onnxruntime-genai.dll"), "x");
            File.WriteAllText(Path.Combine(genaiLib, "onnxruntime-genai-cuda.dll"), "x");

            var cuda = new OnnxGenAiPayloadTuple(OnnxGenAiVariant.Cuda12);

            // The two generic libraries and the GenAI CUDA library are present, but the ONNX Runtime
            // CUDA provider is not, so an accelerated tuple is incomplete.
            Assert.IsNull(OnnxGenAiPayloadStore.FindComplete(root, cuda));

            // Adding the provider library completes it.
            File.WriteAllText(Path.Combine(ortLib, "onnxruntime_providers_cuda.dll"), "x");
            var natives = OnnxGenAiPayloadStore.FindComplete(root, cuda);
            Assert.IsNotNull(natives);
            Assert.AreEqual(2, natives.Count);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [TestMethod]
    public void FindComplete_RejectsAnAcceleratedTupleMissingItsGenAiCudaLibrary()
    {
        var root = Path.Combine(Path.GetTempPath(), "rin-onnxgenai-nogenaicuda-" + Guid.NewGuid().ToString("N"));
        try
        {
            var ortLib = Path.Combine(root, "ort", "lib");
            var genaiLib = Path.Combine(root, "genai", "lib");
            Directory.CreateDirectory(ortLib);
            Directory.CreateDirectory(genaiLib);
            File.WriteAllText(Path.Combine(ortLib, "onnxruntime.dll"), "x");
            File.WriteAllText(Path.Combine(ortLib, "onnxruntime_providers_cuda.dll"), "x");
            File.WriteAllText(Path.Combine(genaiLib, "onnxruntime-genai.dll"), "x");
            // The GenAI CUDA library is absent.

            Assert.IsNull(OnnxGenAiPayloadStore.FindComplete(root, new OnnxGenAiPayloadTuple(OnnxGenAiVariant.Cuda13)));
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [TestMethod]
    public void RequiredLibraries_AreTheGenericPairForCpuAndFourForCuda()
    {
        CollectionAssert.AreEquivalent(
            new[] { "onnxruntime.dll", "onnxruntime-genai.dll" },
            OnnxGenAiPayloadStore.RequiredLibraries(new OnnxGenAiPayloadTuple(OnnxGenAiVariant.Cpu)).ToArray());

        CollectionAssert.AreEquivalent(
            new[]
            {
                "onnxruntime.dll",
                "onnxruntime-genai.dll",
                "onnxruntime_providers_cuda.dll",
                "onnxruntime-genai-cuda.dll",
            },
            OnnxGenAiPayloadStore.RequiredLibraries(new OnnxGenAiPayloadTuple(OnnxGenAiVariant.Cuda12)).ToArray());
    }

    [TestMethod]
    public void FindComplete_IsNullWhenNeitherLibraryIsPresent()
        => Assert.IsNull(OnnxGenAiPayloadStore.FindComplete(
            Path.Combine(Path.GetTempPath(), "rin-onnxgenai-missing-" + Guid.NewGuid().ToString("N")),
            new OnnxGenAiPayloadTuple(OnnxGenAiVariant.Cpu)));

    private static HttpClient Http()
    {
        var http = new HttpClient();
        http.DefaultRequestHeaders.UserAgent.ParseAdd("rin-test");
        return http;
    }
}

/// <summary>
/// How a worker is launched, and the arguments it is given.
/// </summary>
[TestClass]
public sealed class OnnxGenAiWorkerLaunchTests
{
    private static OnnxGenAiPayload Payload(OnnxGenAiVariant variant, params string[] natives) =>
        new(new OnnxGenAiPayloadTuple(variant), @"C:\payload", natives);

    [TestMethod]
    public void Resolve_FrameworkDependentPassesTheManagedAssemblyFirst()
    {
        // Run through the shared dotnet host, the process path is dotnet and it must be handed the
        // managed assembly before the worker switch, or it looks for a command called
        // "--onnx-genai-worker".
        var launch = OnnxGenAiWorkerLaunch.Resolve(
            @"C:\Program Files\dotnet\dotnet.exe",
            [@"C:\app\rin.dll", "serve"]);

        Assert.AreEqual(@"C:\Program Files\dotnet\dotnet.exe", launch.FileName);
        CollectionAssert.AreEqual(new[] { @"C:\app\rin.dll" }, launch.ArgumentPrefix.ToArray());
    }

    [TestMethod]
    public void Resolve_NativeAotPassesNoPrefix()
    {
        // Published as NativeAOT the process path is the application binary and the assembly must
        // not be passed.
        var launch = OnnxGenAiWorkerLaunch.Resolve(@"C:\app\rin.exe", [@"C:\app\rin.exe", "serve"]);

        Assert.AreEqual(@"C:\app\rin.exe", launch.FileName);
        Assert.AreEqual(0, launch.ArgumentPrefix.Count);
    }

    [TestMethod]
    public void Resolve_ThrowsWhenTheProcessPathIsUnknown()
        => Assert.ThrowsExactly<InvalidOperationException>(() => OnnxGenAiWorkerLaunch.Resolve(null, []));

    [TestMethod]
    public void BuildArguments_CarriesNativesModelProviderAndContext()
    {
        var arguments = OnnxGenAiWorkerHost.BuildArguments(
            Payload(OnnxGenAiVariant.Cuda12, @"C:\ort\lib", @"C:\genai\lib"),
            dependencyDirectories: [],
            @"C:\models\phi",
            contextLength: 4096);

        CollectionAssert.AreEqual(
            new[]
            {
                "--onnx-genai-worker",
                "--native", @"C:\ort\lib",
                "--native", @"C:\genai\lib",
                "--model", @"C:\models\phi",
                "--provider", "cuda",
                "--device", "0",
                "--ctx", "4096",
            },
            arguments.ToArray());
    }

    [TestMethod]
    public void BuildArguments_AppendsCudaDependencyDirectoriesAsNativesAfterThePayload()
    {
        // A resolved CUDA toolkit bin is added to the loader search path the same way the payload's
        // own lib directories are - as extra --native entries, after them.
        var arguments = OnnxGenAiWorkerHost.BuildArguments(
            Payload(OnnxGenAiVariant.Cuda12, @"C:\ort\lib", @"C:\genai\lib"),
            dependencyDirectories: [@"C:\CUDA\v12.9\bin"],
            @"C:\models\phi",
            contextLength: null);

        CollectionAssert.AreEqual(
            new[]
            {
                "--onnx-genai-worker",
                "--native", @"C:\ort\lib",
                "--native", @"C:\genai\lib",
                "--native", @"C:\CUDA\v12.9\bin",
                "--model", @"C:\models\phi",
                "--provider", "cuda",
                "--device", "0",
            },
            arguments.ToArray());
    }

    [TestMethod]
    public void BuildArguments_OmitsProviderForACpuTuple()
    {
        var arguments = OnnxGenAiWorkerHost.BuildArguments(
            Payload(OnnxGenAiVariant.Cpu, @"C:\ort\lib"),
            dependencyDirectories: [],
            @"C:\models\phi",
            contextLength: null);

        CollectionAssert.AreEqual(
            new[] { "--onnx-genai-worker", "--native", @"C:\ort\lib", "--model", @"C:\models\phi" },
            arguments.ToArray());
    }

    [TestMethod]
    public void BuildProbeArguments_CarriesProbeSwitchAndProviderButNoModel()
    {
        var arguments = OnnxGenAiWorkerHost.BuildProbeArguments(
            Payload(OnnxGenAiVariant.Cuda13, @"C:\ort\lib", @"C:\genai\lib"),
            dependencyDirectories: [@"C:\CUDA\v13.0\bin"]);

        CollectionAssert.AreEqual(
            new[]
            {
                "--onnx-genai-worker",
                "--probe",
                "--native", @"C:\ort\lib",
                "--native", @"C:\genai\lib",
                "--native", @"C:\CUDA\v13.0\bin",
                "--provider", "cuda",
                "--device", "0",
            },
            arguments.ToArray());

        CollectionAssert.DoesNotContain(arguments.ToArray(), "--model");
    }
}
