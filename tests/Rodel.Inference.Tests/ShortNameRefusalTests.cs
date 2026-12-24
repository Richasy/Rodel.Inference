// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;
using Rodel.Inference.Server;

namespace Rodel.Inference.Tests;

[TestClass]
public sealed class ShortNameRefusalTests
{
    private static IndexState State(IndexOrigin origin = IndexOrigin.Cache, params IndexedModel[] models) =>
        new(
            new ModelIndex(ModelIndex.CurrentSchemaVersion, DateTimeOffset.UtcNow, models),
            origin,
            TimeSpan.FromDays(3),
            Failure: null);

    private static IndexedModel Model() => new(
        "qwen3.6-27b",
        "hf",
        "unsloth/Qwen3.6-27B-GGUF",
        "Qwen/Qwen3.6-27B",
        "apache-2.0",
        [
            new IndexedQuantization("Q8_0", "Qwen3.6-27B-Q8_0.gguf", 30_000_000_000),
            new IndexedQuantization("IQ4_NL", "Qwen3.6-27B-IQ4_NL.gguf", 15_000_000_000),
        ]);

    private static string Render(ModelReference reference, IndexState state, string command = "run") =>
        string.Join("\n", ShortNameRefusal.Compose(reference, state, command));

    [TestMethod]
    public void Compose_NamesTheQualifiedReferenceAsARunnableCommand()
    {
        // The whole point: the alternatives are printed as commands that can be run as written.
        var text = Render(ModelReference.Parse("qwen3.6-27b"), State(IndexOrigin.Cache, Model()));

        StringAssert.Contains(text, "short names are not executable", StringComparison.OrdinalIgnoreCase);
        StringAssert.Contains(text, "rin run hf:unsloth/Qwen3.6-27B-GGUF");
        StringAssert.Contains(text, "rin run hf:unsloth/Qwen3.6-27B-GGUF:IQ4_NL");
        StringAssert.Contains(text, "rin run hf:unsloth/Qwen3.6-27B-GGUF:Q8_0");
    }

    [TestMethod]
    public void Compose_OrdersQuantizationsBySizeAscending()
    {
        var text = Render(ModelReference.Parse("qwen3.6-27b"), State(IndexOrigin.Cache, Model()));

        Assert.IsLessThan(
            text.IndexOf("Q8_0", StringComparison.Ordinal),
            text.IndexOf("IQ4_NL", StringComparison.Ordinal),
            "the smaller quantization is offered first");
    }

    [TestMethod]
    public void Compose_CarriesAQuantizationTheCallerWrote()
    {
        // Somebody who asked for one quantization is offered that one, not a menu of six.
        var text = Render(ModelReference.Parse("qwen3.6-27b:IQ4_NL"), State(IndexOrigin.Cache, Model()));

        StringAssert.Contains(text, "rin run hf:unsloth/Qwen3.6-27B-GGUF:IQ4_NL");
        Assert.IsFalse(text.Contains("Q8_0", StringComparison.Ordinal));
    }

    [TestMethod]
    public void Compose_UsesTheCommandTheUserRan()
    {
        var text = Render(ModelReference.Parse("qwen3.6-27b"), State(IndexOrigin.Cache, Model()), "pull");

        StringAssert.Contains(text, "rin pull hf:unsloth/Qwen3.6-27B-GGUF");
        Assert.IsFalse(text.Contains("rin run ", StringComparison.Ordinal));
    }

    [TestMethod]
    public void Compose_DisclosesTheIndexAge()
    {
        // A stale answer presented as current is the failure ADR 0002 D3 forbids, and the age is
        // the only thing that distinguishes them.
        var text = Render(ModelReference.Parse("qwen3.6-27b"), State(IndexOrigin.Cache, Model()));

        StringAssert.Contains(text, "3 day(s) old");
    }

    [TestMethod]
    public void Compose_NamesNearMissesForAnUnknownName()
    {
        // RamaLama #1263: its own hard error left users with no way to discover which names were
        // valid, and it had to add `ramalama info` afterwards.
        var text = Render(ModelReference.Parse("qwen3"), State(IndexOrigin.Cache, Model()));

        StringAssert.Contains(text, "qwen3.6-27b");
        StringAssert.Contains(text, "rin search qwen3");
    }

    [TestMethod]
    public void Compose_OffersExactlyWhatSearchWouldReturn()
    {
        // The suggestion has to be reproducible by the command it recommends, so both use the
        // index's own search rather than two definitions of "near".
        var state = State(IndexOrigin.Cache, Model());
        var text = Render(ModelReference.Parse("Qwen"), state);

        foreach (var expected in state.Index.Search("Qwen").Select(m => m.Alias))
        {
            StringAssert.Contains(text, expected);
        }
    }

    [TestMethod]
    public void Compose_PointsAtTheDirectFormWhenNothingIsNear()
    {
        var text = Render(ModelReference.Parse("nothinglikethis"), State(IndexOrigin.Cache, Model()));

        StringAssert.Contains(text, "rin run hf:owner/repository:QUANT");
        StringAssert.Contains(text, "Search for one:");
        Assert.IsFalse(text.Contains("Close matches", StringComparison.Ordinal));

        // "See what those name" has no referent when nothing was named.
        Assert.IsFalse(text.Contains("those", StringComparison.OrdinalIgnoreCase));
    }

    [TestMethod]
    public void Compose_AsksForAnIndexWhenThereIsNone()
    {
        // "No index" and "not in the index" have different remedies, so they are different answers.
        var text = Render(ModelReference.Parse("qwen3.6-27b"), State(IndexOrigin.None));

        StringAssert.Contains(text, "rin index refresh");
        StringAssert.Contains(text, "rin run hf:owner/repository:QUANT");
    }

    [TestMethod]
    public void Compose_NeverPrompts()
    {
        // Podman's enforcing mode does prompt, and the prompt is what broke: #16629 in tmux and the
        // VS Code terminal, #11489 in a non-interactive VM shell, #12320 for API clients. winget
        // lists the alternatives and refuses instead, pinned by its own end-to-end test.
        foreach (var reference in new[] { "qwen3.6-27b", "qwen3", "nothinglikethis" })
        {
            var text = Render(ModelReference.Parse(reference), State(IndexOrigin.Cache, Model()));

            foreach (var prompt in new[] { "[y/N]", "(y/n)", "Select", "Choose", "Enter a number", "?" })
            {
                Assert.IsFalse(
                    text.Contains(prompt, StringComparison.OrdinalIgnoreCase),
                    $"'{reference}' produced a prompt-like '{prompt}': resolution must not depend on a terminal.");
            }
        }
    }
}
