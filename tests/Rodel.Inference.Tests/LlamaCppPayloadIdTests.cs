using Rodel.Inference.Runtime.LlamaCpp;

namespace Rodel.Inference.Tests;

[TestClass]
public sealed class LlamaCppPayloadIdTests
{
    [TestMethod]
    public void ToAssetName_MatchesTheUpstreamReleaseNaming()
    {
        // Verified against the llama.cpp b10107 release assets.
        var cuda = new LlamaCppPayloadId("win", "cuda-13.3", "x64");

        Assert.AreEqual("llama-b10107-bin-win-cuda-13.3-x64.zip", cuda.ToAssetName("b10107"));
    }

    [TestMethod]
    public void Cpu_ProducesTheFallbackPayload()
    {
        var cpu = LlamaCppPayloadId.Cpu("win", "x64");

        Assert.AreEqual("llama-b10107-bin-win-cpu-x64.zip", cpu.ToAssetName("b10107"));
        Assert.AreEqual("win-cpu-x64", cpu.ToString());
    }
}
