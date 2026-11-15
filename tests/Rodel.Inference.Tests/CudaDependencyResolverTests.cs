// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Runtime.Onnx;

namespace Rodel.Inference.Tests;

/// <summary>
/// Resolving the trusted CUDA toolkit directory a CUDA payload's provider needs on the loader search
/// path, behaviourally and from an injected environment — no CUDA on the test machine.
/// </summary>
/// <remarks>
/// The live failure this guards: on an RTX 4090 whose driver reports a UMD of 13.3 but whose only
/// toolkit is CUDA 12.9, both the CUDA 13 and CUDA 12 payloads failed to load their provider with
/// <c>Failed to load shared library</c>, because the secure loader
/// (<see cref="OnnxNativeLoader"/> calls <c>SetDefaultDllDirectories</c>) removed the broad
/// <c>PATH</c>, and the ONNX Runtime archive does not carry the CUDA runtime libraries. Adding the
/// toolkit's <c>bin</c> makes CUDA 12 load; CUDA 13 still — correctly — cannot, because
/// <c>cublas64_13.dll</c> is nowhere installed.
/// </remarks>
[TestClass]
public sealed class CudaDependencyResolverTests
{
    [TestMethod]
    public void Resolve_Cpu_AddsNothingAndDoesNotFail()
    {
        var resolution = CudaDependencyResolver.Resolve(
            new OnnxGenAiPayloadTuple(OnnxGenAiVariant.Cpu),
            new FakeCudaEnvironment());

        Assert.AreEqual(0, resolution.Directories.Count);
        Assert.IsNull(resolution.Failure);
    }

    [TestMethod]
    public void Resolve_Cuda12_SelectsAnInstalledV129Toolkit()
    {
        // CUDA_PATH points at the 12.9 toolkit, whose bin carries the CUDA 12 runtime libraries.
        var environment = new FakeCudaEnvironment()
            .Variable("CUDA_PATH", @"C:\CUDA\v12.9")
            .Toolkit(@"C:\CUDA\v12.9\bin", 12);

        var resolution = CudaDependencyResolver.Resolve(
            new OnnxGenAiPayloadTuple(OnnxGenAiVariant.Cuda12),
            environment);

        Assert.IsNull(resolution.Failure);
        CollectionAssert.AreEqual(new[] { @"C:\CUDA\v12.9\bin" }, resolution.Directories.ToArray());
    }

    [TestMethod]
    public void Resolve_Cuda13_RefusesTheSameCuda12RootAndNamesTheMissingLibraries()
    {
        // The exact live failure: only a CUDA 12 toolkit is installed, and the CUDA 13 build imports
        // cublas64_13.dll, which is absent. This is refused with a diagnosis, not "failed to load".
        var environment = new FakeCudaEnvironment()
            .Variable("CUDA_PATH", @"C:\CUDA\v12.9")
            .Toolkit(@"C:\CUDA\v12.9\bin", 12);

        var resolution = CudaDependencyResolver.Resolve(
            new OnnxGenAiPayloadTuple(OnnxGenAiVariant.Cuda13),
            environment);

        Assert.AreEqual(0, resolution.Directories.Count);
        Assert.IsNotNull(resolution.Failure);
        StringAssert.Contains(resolution.Failure, "cublas64_13.dll", StringComparison.Ordinal);
        StringAssert.Contains(resolution.Failure, "cublasLt64_13.dll", StringComparison.Ordinal);
        StringAssert.Contains(resolution.Failure, @"C:\CUDA\v12.9\bin", StringComparison.Ordinal);
        // It names the CUDA 12 toolkit that is present, so the reason is a diagnosis.
        StringAssert.Contains(resolution.Failure, "CUDA 12 toolkit is installed", StringComparison.Ordinal);
    }

    [TestMethod]
    public void Resolve_VersionSpecificEnvironmentTakesPrecedenceOverCudaPath()
    {
        // Both a version-specific variable and CUDA_PATH point at qualifying toolkits; the
        // version-specific one wins, because it names an exact toolkit rather than "the current one".
        var environment = new FakeCudaEnvironment()
            .Variable("CUDA_PATH_V12_9", @"C:\versioned")
            .Variable("CUDA_PATH", @"C:\current")
            .Toolkit(@"C:\versioned\bin", 12)
            .Toolkit(@"C:\current\bin", 12);

        var resolution = CudaDependencyResolver.Resolve(
            new OnnxGenAiPayloadTuple(OnnxGenAiVariant.Cuda12),
            environment);

        CollectionAssert.AreEqual(new[] { @"C:\versioned\bin" }, resolution.Directories.ToArray());
    }

    [TestMethod]
    public void Resolve_FallsBackToTheStandardProgramFilesInstall()
    {
        // No environment variable is set; the standard install location is scanned, newest first.
        var environment = new FakeCudaEnvironment
        {
            ProgramFilesDirectory = @"C:\Program Files",
        };
        environment
            .Directory(@"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9")
            .Toolkit(@"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin", 12);

        var resolution = CudaDependencyResolver.Resolve(
            new OnnxGenAiPayloadTuple(OnnxGenAiVariant.Cuda12),
            environment);

        CollectionAssert.AreEqual(
            new[] { @"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin" },
            resolution.Directories.ToArray());
    }

    [TestMethod]
    public void Resolve_WithNoToolkitAnywhere_FailsSayingNoneWasFound()
    {
        var resolution = CudaDependencyResolver.Resolve(
            new OnnxGenAiPayloadTuple(OnnxGenAiVariant.Cuda12),
            new FakeCudaEnvironment());

        Assert.AreEqual(0, resolution.Directories.Count);
        Assert.IsNotNull(resolution.Failure);
        StringAssert.Contains(resolution.Failure, "no CUDA toolkit installation was found", StringComparison.Ordinal);
        StringAssert.Contains(resolution.Failure, "cublas64_12.dll", StringComparison.Ordinal);
    }

    [TestMethod]
    public void Resolve_ThenBuildArguments_AddsTheDependencyDirOnlyForTheMatchingAcceleratedTuple()
    {
        var environment = new FakeCudaEnvironment()
            .Variable("CUDA_PATH", @"C:\CUDA\v12.9")
            .Toolkit(@"C:\CUDA\v12.9\bin", 12);

        // The accelerated CUDA 12 tuple resolves the toolkit bin, and it appears as a --native.
        var cuda = new OnnxGenAiPayloadTuple(OnnxGenAiVariant.Cuda12);
        var cudaPayload = new OnnxGenAiPayload(cuda, @"C:\payload", [@"C:\ort\lib", @"C:\genai\lib"]);
        var cudaArgs = OnnxGenAiWorkerHost.BuildArguments(
            cudaPayload,
            CudaDependencyResolver.Resolve(cuda, environment).Directories,
            @"C:\models\phi",
            contextLength: null);

        CollectionAssert.Contains(cudaArgs.ToArray(), @"C:\CUDA\v12.9\bin");

        // The CPU tuple resolves nothing, so no toolkit directory reaches its arguments even when a
        // toolkit is installed.
        var cpu = new OnnxGenAiPayloadTuple(OnnxGenAiVariant.Cpu);
        var cpuPayload = new OnnxGenAiPayload(cpu, @"C:\payload", [@"C:\ort\lib"]);
        var cpuArgs = OnnxGenAiWorkerHost.BuildArguments(
            cpuPayload,
            CudaDependencyResolver.Resolve(cpu, environment).Directories,
            @"C:\models\phi",
            contextLength: null);

        CollectionAssert.DoesNotContain(cpuArgs.ToArray(), @"C:\CUDA\v12.9\bin");
    }

    /// <summary>An injected environment and filesystem: no machine CUDA is read.</summary>
    private sealed class FakeCudaEnvironment : ICudaToolkitEnvironment
    {
        private readonly Dictionary<string, string> _variables = new(StringComparer.OrdinalIgnoreCase);
        private readonly HashSet<string> _directories = new(StringComparer.OrdinalIgnoreCase);
        private readonly HashSet<string> _files = new(StringComparer.OrdinalIgnoreCase);

        public string? ProgramFilesDirectory { get; set; }

        public IEnumerable<string> VariableNames => _variables.Keys;

        public string? GetVariable(string name) => _variables.GetValueOrDefault(name);

        public bool DirectoryExists(string path) => _directories.Contains(path);

        public IEnumerable<string> EnumerateDirectories(string path) =>
            _directories.Where(directory =>
                string.Equals(System.IO.Path.GetDirectoryName(directory), path, StringComparison.OrdinalIgnoreCase));

        public bool FileExists(string path) => _files.Contains(path);

        public FakeCudaEnvironment Variable(string name, string value)
        {
            _variables[name] = value;
            return this;
        }

        public FakeCudaEnvironment Directory(string path)
        {
            _directories.Add(path);
            return this;
        }

        /// <summary>Registers a toolkit bin directory carrying the given CUDA majors' runtime libraries.</summary>
        public FakeCudaEnvironment Toolkit(string binDirectory, params int[] majors)
        {
            _directories.Add(binDirectory);
            foreach (var major in majors)
            {
                _files.Add(System.IO.Path.Combine(binDirectory, $"cublas64_{major}.dll"));
                _files.Add(System.IO.Path.Combine(binDirectory, $"cublasLt64_{major}.dll"));
            }

            return this;
        }
    }
}
