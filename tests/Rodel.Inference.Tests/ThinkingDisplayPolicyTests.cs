// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Server;

namespace Rodel.Inference.Tests;

/// <summary>
/// Pins the two rules that decide what a run shows of a model's reasoning.
/// </summary>
/// <remarks>
/// Both are pure functions of things known before a single token arrives, which is what makes them
/// assertable at all — the alternative for each was a decision taken from the stream, by which point
/// the window it applies to has closed.
/// </remarks>
[TestClass]
public sealed class ThinkingDisplayPolicyTests
{
    [TestMethod]
    public void ShouldShow_ReadsTheDestination_OnlyUnderAuto()
    {
        // The whole point of three values rather than a boolean: two of them are statements about
        // what the user wants, and one is a statement about where the output is going.
        Assert.IsTrue(ThinkingDisplayPolicy.ShouldShow(ThinkingDisplay.Auto, rendering: true));
        Assert.IsFalse(ThinkingDisplayPolicy.ShouldShow(ThinkingDisplay.Auto, rendering: false));

        Assert.IsTrue(ThinkingDisplayPolicy.ShouldShow(ThinkingDisplay.Always, rendering: true));
        Assert.IsTrue(ThinkingDisplayPolicy.ShouldShow(ThinkingDisplay.Always, rendering: false));

        Assert.IsFalse(ThinkingDisplayPolicy.ShouldShow(ThinkingDisplay.Never, rendering: true));
        Assert.IsFalse(ThinkingDisplayPolicy.ShouldShow(ThinkingDisplay.Never, rendering: false));
    }

    [TestMethod]
    public void ShouldShow_CoversEveryDeclaredMode()
    {
        // A mode added without deciding what it does to a redirected stream would otherwise fall
        // into the default arm and quietly behave as auto.
        foreach (var mode in Enum.GetValues<ThinkingDisplay>())
        {
            _ = ThinkingDisplayPolicy.ShouldShow(mode, rendering: true);
        }

        Assert.AreEqual(3, Enum.GetValues<ThinkingDisplay>().Length);
    }

    [TestMethod]
    public void SpinnerLabel_ComesFromWhatTheModelDeclares()
    {
        // Read from the GGUF, so it is known when the request is sent — which is the only window
        // the spinner is alive for. Deriving it from a ReasoningDelta would mean the word could
        // only ever be chosen after there was nothing left to label.
        Assert.AreEqual(
            "thinking",
            ThinkingDisplayPolicy.SpinnerLabel(ModelCapabilities.Chat | ModelCapabilities.Reasoning));

        Assert.AreEqual(
            "generating",
            ThinkingDisplayPolicy.SpinnerLabel(ModelCapabilities.Chat | ModelCapabilities.Tools));

        // A model nothing could be read from is "generating": the honest word, rather than a claim
        // about reasoning that no header supported.
        Assert.AreEqual("generating", ThinkingDisplayPolicy.SpinnerLabel(ModelCapabilities.None));
    }
}
