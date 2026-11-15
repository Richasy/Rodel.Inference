// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;
using Rodel.Inference.Server;

namespace Rodel.Inference.Tests;

/// <summary>
/// Two closed sets, held closed.
/// </summary>
/// <remarks>
/// Both carried a value nothing could produce and nothing read — a capability for speculative
/// decoding and a manifest layer role for a draft model. See ADR 0027 for why speculation cannot
/// be a property of one model. These assertions are what makes the next such value fail a build
/// rather than sit in a package advertising something the product cannot do.
/// </remarks>
[TestClass]
public sealed class ContractSetTests
{
    [TestMethod]
    public void EveryCapabilityIsNamedByTheCommandThatReportsThem()
    {
        // A flag with no phrase is a flag nothing in the product can explain. `Speculation` had
        // none, because it also had no producer, and `rin fit` could never have printed it.
        //
        // Counted rather than matched against expected wording: the phrases are prose and may be
        // improved, but one phrase per declared flag is a fact. A flag nobody named contributes
        // nothing to the list, so the count is short and this fails.
        var all = ModelCapabilities.None;
        var declared = 0;

        foreach (var capability in Enum.GetValues<ModelCapabilities>())
        {
            if (capability is ModelCapabilities.None)
            {
                continue;
            }

            all |= capability;
            declared++;
        }

        var glyphs = ConsoleGlyphs.Ascii;
        var named = FitCommand.Describe(all, glyphs).Split($" {glyphs.Separator} ");

        Assert.HasCount(declared, named, $"named: {string.Join(", ", named)}");
    }

    [TestMethod]
    public void EveryCapabilityCanBeRaisedByTheOnlyThingThatRaisesThem()
    {
        // `GgufModelInspector` is the sole producer, so a flag it never sets is unreachable. The
        // list is written out rather than derived: adding a capability should require stating
        // here what raises it, which is the step that was missed.
        var producible =
            ModelCapabilities.Chat
            | ModelCapabilities.Completion
            | ModelCapabilities.Embedding
            | ModelCapabilities.Reranking
            | ModelCapabilities.Vision
            | ModelCapabilities.Audio
            | ModelCapabilities.Tools
            | ModelCapabilities.StructuredOutput
            | ModelCapabilities.Reasoning
            | ModelCapabilities.SpeechSynthesis;

        var declared = ModelCapabilities.None;
        foreach (var capability in Enum.GetValues<ModelCapabilities>())
        {
            declared |= capability;
        }

        Assert.AreEqual(producible, declared, "a declared capability that nothing can raise");
    }

    [TestMethod]
    public void EveryLayerRoleIsOneTheAcquisitionPathCanWrite()
    {
        // `ModelAcquisition` adds `Model` for each weights shard and `Projector` for an mmproj,
        // and nothing else. A third role would be stored, required to be present by
        // `ModelLocator`'s completeness check, counted by `TotalSizeBytes`, and never loaded.
        CollectionAssert.AreEquivalent(
            new[] { ModelLayerRole.Model, ModelLayerRole.Projector },
            Enum.GetValues<ModelLayerRole>());
    }
}
