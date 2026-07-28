using Rodel.Inference.Runtime.LlamaCpp;

namespace Rodel.Inference.Tests;

[TestClass]
public sealed class LlamaServerArgumentsTests
{
    private static string Join(IReadOnlyList<string> arguments) => string.Join(' ', arguments);

    [TestMethod]
    public void BindsToLoopbackAndRequiresAToken()
    {
        // A worker is an implementation detail of this host, never a service on the network.
        var arguments = LlamaServerArguments.Build("m.gguf", 51234, "token", new ModelLoadOptions());

        StringAssert.Contains(Join(arguments), "--host 127.0.0.1");
        StringAssert.Contains(Join(arguments), "--port 51234");
        StringAssert.Contains(Join(arguments), "--api-key token");
    }

    [TestMethod]
    public void EnablesJinjaSoTheControlPlaneOwnsRendering()
    {
        var arguments = LlamaServerArguments.Build("m.gguf", 1, "t", new ModelLoadOptions());

        CollectionAssert.Contains(arguments.ToArray(), "--jinja");
    }

    [TestMethod]
    public void RequestsTheVerbosityThatCarriesTheMemoryReport()
    {
        // The per-buffer allocation lines the supervisor reconciles against are only emitted at
        // verbosity 4. Without this the worker loads silently and the estimate is never checked.
        var arguments = Join(LlamaServerArguments.Build("m.gguf", 1, "t", new ModelLoadOptions()));

        StringAssert.Contains(arguments, "--log-verbosity 4");
    }

    [TestMethod]
    public void OmitsDetectionFlagsUnlessTheCallerWasExplicit()
    {
        // llama-server sees the loaded model and the live device state, so its own detection of
        // layer offload, threads and flash attention is better informed than ours.
        var arguments = Join(LlamaServerArguments.Build("m.gguf", 1, "t", new ModelLoadOptions()));

        Assert.IsFalse(arguments.Contains("--n-gpu-layers", StringComparison.Ordinal));
        Assert.IsFalse(arguments.Contains("--threads", StringComparison.Ordinal));
        Assert.IsFalse(arguments.Contains("--flash-attn", StringComparison.Ordinal));
        Assert.IsFalse(arguments.Contains("--ctx-size", StringComparison.Ordinal));
    }

    [TestMethod]
    public void PassesExplicitLoadOptions()
    {
        var options = new ModelLoadOptions
        {
            ContextLength = 8192,
            ParallelSequences = 4,
            GpuLayers = 28,
            BatchSize = 512,
        };

        var arguments = Join(LlamaServerArguments.Build("m.gguf", 1, "t", options));

        StringAssert.Contains(arguments, "--ctx-size 8192");
        StringAssert.Contains(arguments, "--parallel 4");
        StringAssert.Contains(arguments, "--n-gpu-layers 28");
        StringAssert.Contains(arguments, "--batch-size 512");
    }

    [TestMethod]
    public void PassesGpuLayersZeroToForceCpu()
    {
        // Zero is a meaningful value, not an absent one: it means CPU only.
        var options = new ModelLoadOptions { GpuLayers = 0 };

        StringAssert.Contains(Join(LlamaServerArguments.Build("m.gguf", 1, "t", options)), "--n-gpu-layers 0");
    }

    [TestMethod]
    public void PassesAProjectorWhenTheModelHasOne()
    {
        var arguments = Join(LlamaServerArguments.Build("m.gguf", 1, "t", new ModelLoadOptions(), "mmproj.gguf"));

        StringAssert.Contains(arguments, "--mmproj mmproj.gguf");
    }

    [TestMethod]
    public void RestrictsDevicesThroughTheEnvironment()
    {
        // The vendor runtimes read these at initialization, before any argument is parsed.
        var environment = LlamaServerArguments.BuildEnvironment(["CUDA0", "CUDA2"]);

        Assert.AreEqual("0,2", environment["CUDA_VISIBLE_DEVICES"]);
    }

    [TestMethod]
    public void MapsAmdDevicesToTheirOwnVariable()
    {
        var environment = LlamaServerArguments.BuildEnvironment(["ROCm1"]);

        Assert.AreEqual("1", environment["HIP_VISIBLE_DEVICES"]);
        Assert.IsFalse(environment.ContainsKey("CUDA_VISIBLE_DEVICES"));
    }

    [TestMethod]
    public void LeavesDeviceChoiceToTheBackendWhenUnrestricted()
    {
        Assert.AreEqual(0, LlamaServerArguments.BuildEnvironment([]).Count);
    }

    [TestMethod]
    public void RejectsAnEmptyApiKey()
    {
        Assert.Throws<ArgumentException>(() =>
            LlamaServerArguments.Build("m.gguf", 1, string.Empty, new ModelLoadOptions()));
    }
}

[TestClass]
public sealed class ProcessJobTests
{
    [TestMethod]
    public void CreateReturnsAJobOnWindowsAndNullElsewhere()
    {
        var (job, failure) = ProcessJob.Create();
        using var scoped = job;

        if (OperatingSystem.IsWindows())
        {
            Assert.IsNotNull(job);
            Assert.IsNull(failure);
        }
        else
        {
            Assert.IsNull(job);
        }
    }

    [TestMethod]
    public void DisposeIsIdempotent()
    {
        var (job, _) = ProcessJob.Create();

        job?.Dispose();
        job?.Dispose();
    }

    [TestMethod]
    public void AssignThrowsAfterDispose()
    {
        var (job, _) = ProcessJob.Create();
        if (job is null)
        {
            return;
        }

        job.Dispose();

        Assert.Throws<ObjectDisposedException>(() => job.Assign(nint.Zero));
    }

    [TestMethod]
    public void AssignReportsWhyAProcessWasNotEnrolled()
    {
        // The reason is the whole point: an unprotected worker is otherwise indistinguishable from
        // a protected one, and the guarantee would stop applying without anyone noticing.
        if (!OperatingSystem.IsWindows())
        {
            return;
        }

        var (job, _) = ProcessJob.Create();
        using var scoped = job;
        Assert.IsNotNull(job);

        var failure = job.Assign(nint.Zero);

        Assert.IsNotNull(failure);
        StringAssert.Contains(failure, "AssignProcessToJobObject");
    }
}
