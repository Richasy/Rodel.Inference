// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Server;

namespace Rodel.Inference.Tests;

/// <summary>
/// Where an interactive run executes, for every combination of the inputs.
/// </summary>
/// <remarks>
/// Asserted as data: no service, no sockets, no model. The decision is a function of four things —
/// whether a private worker was asked for outright, whether anything was pinned, whether a service
/// answered, and whether that service serves this model — so all four are supplied directly.
/// </remarks>
[TestClass]
public sealed class RunPlacementPolicyTests
{
    private static readonly Uri Service = new("http://127.0.0.1:11922/");

    private static RunPlacement Decide(
        bool local = false,
        int? contextLength = null,
        int? gpuLayers = null,
        Uri? endpoint = null,
        bool serviceHasModel = false)
        => RunPlacementPolicy.Decide(local, contextLength, gpuLayers, endpoint, serviceHasModel);

    /// <summary>
    /// The reason this exists. A service holds one copy for the whole machine, and a run that loads
    /// its own beside it pays for the weights twice.
    /// </summary>
    [TestMethod]
    public void Decide_AttachesWhenAServiceServesTheModelAndNothingWasPinned()
    {
        var placement = Decide(endpoint: Service, serviceHasModel: true);

        Assert.AreEqual(RunTarget.Attached, placement.Target);
        StringAssert.Contains(placement.Explanation, "127.0.0.1:11922");
        StringAssert.Contains(placement.Explanation, "keeps the model loaded");
    }

    [TestMethod]
    public void Decide_RunsPrivatelyWhenNoServiceAnswered()
    {
        var placement = Decide();

        Assert.AreEqual(RunTarget.Private, placement.Target);
        StringAssert.Contains(placement.Explanation, "no service is running");
        StringAssert.Contains(placement.Explanation, "rin serve");
    }

    /// <summary>
    /// A service is pinned to the store it was installed against, so it can be running and still
    /// not serve what was just pulled into a different one. Asking it what it serves is the only
    /// answer that cannot be stale; comparing paths would be a second source of truth.
    /// </summary>
    [TestMethod]
    public void Decide_RunsPrivatelyWhenTheServiceDoesNotServeThisModel()
    {
        var placement = Decide(endpoint: Service, serviceHasModel: false);

        Assert.AreEqual(RunTarget.Private, placement.Target);
        StringAssert.Contains(placement.Explanation, "does not serve this model");
        StringAssert.Contains(placement.Explanation, "127.0.0.1:11922");
    }

    // ---- Anything pinned means a private worker ------------------------------------------------

    /// <summary>
    /// Context length is decided when a model loads. Attaching with it pinned leaves only two other
    /// behaviours, and both are filed defects elsewhere: silently dropping the value is LM Studio
    /// <see href="https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues/1463">#1463</see>, and
    /// silently reloading the service's copy evicts a model other applications are using — ollama
    /// <see href="https://github.com/ollama/ollama/issues/8029">#8029</see>.
    /// </summary>
    [TestMethod]
    public void Decide_RunsPrivatelyWhenTheContextLengthIsPinned()
    {
        var placement = Decide(contextLength: 4096, endpoint: Service, serviceHasModel: true);

        Assert.AreEqual(RunTarget.Private, placement.Target);
        StringAssert.Contains(placement.Explanation, "--ctx");
        StringAssert.Contains(placement.Explanation, "decided when a model loads");
    }

    [TestMethod]
    public void Decide_RunsPrivatelyWhenTheLayerOffloadIsPinned()
    {
        var placement = Decide(gpuLayers: 20, endpoint: Service, serviceHasModel: true);

        Assert.AreEqual(RunTarget.Private, placement.Target);
        StringAssert.Contains(placement.Explanation, "--gpu-layers");
    }

    [TestMethod]
    public void Decide_NamesBothWhenBothWerePinned()
    {
        var placement = Decide(contextLength: 4096, gpuLayers: 20, endpoint: Service, serviceHasModel: true);

        Assert.AreEqual(RunTarget.Private, placement.Target);
        StringAssert.Contains(placement.Explanation, "--ctx and --gpu-layers");
    }

    /// <summary>
    /// Zero is a pinned value, not an absent one: it means CPU only, which a service holding the
    /// model on a device cannot provide.
    /// </summary>
    [TestMethod]
    public void Decide_TreatsZeroLayersAsPinned()
    {
        var placement = Decide(gpuLayers: 0, endpoint: Service, serviceHasModel: true);

        Assert.AreEqual(RunTarget.Private, placement.Target);
    }

    // ---- The escape hatch ----------------------------------------------------------------------

    [TestMethod]
    public void Decide_HonoursLocalEvenWhenAServiceIsAvailable()
    {
        var placement = Decide(local: true, endpoint: Service, serviceHasModel: true);

        Assert.AreEqual(RunTarget.Private, placement.Target);
        StringAssert.Contains(placement.Explanation, "--local");
    }

    /// <summary>
    /// An explicit request outranks a pinned option, so the reason names what the caller typed
    /// rather than something they would have to infer.
    /// </summary>
    [TestMethod]
    public void Decide_ReportsLocalRatherThanThePinnedOptionWhenBothApply()
    {
        var placement = Decide(local: true, contextLength: 4096, endpoint: Service, serviceHasModel: true);

        Assert.AreEqual(RunTarget.Private, placement.Target);
        StringAssert.Contains(placement.Explanation, "--local");
    }

    // ---- Every outcome explains itself ----------------------------------------------------------

    /// <summary>
    /// A run that quietly changed where it executed would be a run whose memory cost nobody can
    /// account for, so every path carries a sentence and every sentence ends like one.
    /// </summary>
    [TestMethod]
    public void Decide_AlwaysExplainsItself()
    {
        RunPlacement[] all =
        [
            Decide(endpoint: Service, serviceHasModel: true),
            Decide(),
            Decide(endpoint: Service),
            Decide(contextLength: 1),
            Decide(gpuLayers: 1),
            Decide(local: true),
        ];

        foreach (var placement in all)
        {
            Assert.IsFalse(
                string.IsNullOrWhiteSpace(placement.Explanation),
                "Every placement must say why it was chosen.");

            Assert.IsTrue(
                placement.Explanation.EndsWith('.') || placement.Explanation.EndsWith("rin serve", StringComparison.Ordinal),
                $"Unfinished explanation: {placement.Explanation}");
        }
    }
}
