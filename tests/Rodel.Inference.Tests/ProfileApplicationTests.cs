// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;

namespace Rodel.Inference.Tests;

/// <summary>
/// What a profile does to a request, pinned because it is the one place both the daemon and an
/// embedded engine go through and the two must not be able to disagree.
/// </summary>
[TestClass]
public sealed class ProfileApplicationTests
{
    private static InferenceProfile Profile(
        string? system = null,
        IReadOnlyList<ChatMessage>? prefix = null,
        SamplingOptions? sampling = null) =>
        new()
        {
            Name = "coder",
            Model = "hf:owner/repo:Q4_K_M",
            System = system,
            Messages = prefix ?? [],
            Sampling = sampling,
        };

    private static string TextOf(ChatMessage message) =>
        string.Concat(message.Content.OfType<ContentPart.Text>().Select(part => part.Value));

    /// <summary>
    /// Joined rather than replaced. Replacement is ollama's rule, and it lets any client that
    /// sends a boilerplate system message of its own erase the instruction the profile carries.
    /// </summary>
    [TestMethod]
    public void JoinsTheProfilePromptWithTheCallersIntoOneMessage()
    {
        var result = ProfileApplication.Apply(
            Profile(system: "You review C#."),
            new InferenceRequest(
            [
                ChatMessage.FromText(ChatRole.System, "Answer in Chinese."),
                ChatMessage.FromText(ChatRole.User, "Review this."),
            ]));

        Assert.AreEqual(2, result.Messages.Count);
        Assert.AreEqual(ChatRole.System, result.Messages[0].Role);
        Assert.AreEqual("You review C#.\n\nAnswer in Chinese.", TextOf(result.Messages[0]));
        Assert.AreEqual(ChatRole.User, result.Messages[1].Role);
    }

    [TestMethod]
    public void UsesTheProfilePromptWhenTheRequestCarriesNone()
    {
        var result = ProfileApplication.Apply(
            Profile(system: "You review C#."),
            new InferenceRequest([ChatMessage.FromText(ChatRole.User, "Review this.")]));

        Assert.AreEqual(ChatRole.System, result.Messages[0].Role);
        Assert.AreEqual("You review C#.", TextOf(result.Messages[0]));
    }

    [TestMethod]
    public void LeavesTheRequestUntouchedWhenTheProfileHasNoPrompt()
    {
        var result = ProfileApplication.Apply(
            Profile(),
            new InferenceRequest(
            [
                ChatMessage.FromText(ChatRole.System, "Answer in Chinese."),
                ChatMessage.FromText(ChatRole.User, "Review this."),
            ]));

        Assert.AreEqual(2, result.Messages.Count);
        Assert.AreEqual("Answer in Chinese.", TextOf(result.Messages[0]));
    }

    [TestMethod]
    public void AddsNoSystemMessageWhenNeitherSideHasOne()
    {
        var result = ProfileApplication.Apply(
            Profile(),
            new InferenceRequest([ChatMessage.FromText(ChatRole.User, "Review this.")]));

        Assert.AreEqual(1, result.Messages.Count);
        Assert.AreEqual(ChatRole.User, result.Messages[0].Role);
    }

    /// <summary>
    /// Re-inserted on every request rather than seeded once into a session, because a client
    /// replays its whole history and cannot know the prefix exists.
    /// </summary>
    [TestMethod]
    public void PutsThePrefixAfterTheSystemMessageAndBeforeTheCallers()
    {
        var result = ProfileApplication.Apply(
            Profile(
                system: "You review C#.",
                prefix:
                [
                    ChatMessage.FromText(ChatRole.User, "Example in."),
                    ChatMessage.FromText(ChatRole.Assistant, "Example out."),
                ]),
            new InferenceRequest([ChatMessage.FromText(ChatRole.User, "The real question.")]));

        CollectionAssert.AreEqual(
            new[] { ChatRole.System, ChatRole.User, ChatRole.Assistant, ChatRole.User },
            result.Messages.Select(message => message.Role).ToArray());
        Assert.AreEqual("Example in.", TextOf(result.Messages[1]));
        Assert.AreEqual("The real question.", TextOf(result.Messages[3]));
    }

    [TestMethod]
    public void LeavesASystemMessageThatIsNotAtTheFrontWhereItIs()
    {
        var result = ProfileApplication.Apply(
            Profile(system: "You review C#."),
            new InferenceRequest(
            [
                ChatMessage.FromText(ChatRole.User, "First."),
                ChatMessage.FromText(ChatRole.System, "A mid-conversation instruction."),
            ]));

        Assert.AreEqual(3, result.Messages.Count);
        Assert.AreEqual("You review C#.", TextOf(result.Messages[0]));
        Assert.AreEqual(ChatRole.User, result.Messages[1].Role);
        Assert.AreEqual(ChatRole.System, result.Messages[2].Role);
    }

    /// <summary>
    /// Field by field. Taking whichever object is non-null whole would make a caller who set only
    /// the temperature lose every other value the profile carried.
    /// </summary>
    [TestMethod]
    public void FillsInOnlyTheSamplingFieldsTheCallerLeftUnset()
    {
        var merged = ProfileApplication.Merge(
            new SamplingOptions
            {
                Temperature = 0.2f,
                TopP = 0.9f,
                MaxTokens = 512,
                StopSequences = ["</review>"],
            },
            new SamplingOptions { Temperature = 0.9f });

        Assert.AreEqual(0.9f, merged!.Temperature, "the caller's value must win");
        Assert.AreEqual(0.9f, merged.TopP, "the profile's value must survive");
        Assert.AreEqual(512, merged.MaxTokens);
        CollectionAssert.AreEqual(new[] { "</review>" }, merged.StopSequences.ToArray());
    }

    [TestMethod]
    public void ACallersStopListReplacesTheProfilesRatherThanAddingToIt()
    {
        var merged = ProfileApplication.Merge(
            new SamplingOptions { StopSequences = ["</review>"] },
            new SamplingOptions { StopSequences = ["END"] });

        CollectionAssert.AreEqual(new[] { "END" }, merged!.StopSequences.ToArray());
    }

    [TestMethod]
    public void MergingWithNothingOnEitherSideKeepsTheOther()
    {
        var profile = new SamplingOptions { Temperature = 0.2f };

        Assert.AreSame(profile, ProfileApplication.Merge(profile, null));
        Assert.AreSame(profile, ProfileApplication.Merge(null, profile));
        Assert.IsNull(ProfileApplication.Merge(null, null));
    }

    /// <summary>
    /// The ordered list is command line, then profile, then the backend's own default — one list
    /// rather than nested fallbacks, so nothing can disagree with the table the docs print.
    /// </summary>
    [TestMethod]
    public void TheCommandLineBeatsTheProfileWhichBeatsTheBackend()
    {
        var profile = new ModelLoadOptions { ContextLength = 8192, GpuLayers = 20 };

        var overridden = ProfileApplication.WithOverrides(profile, contextLength: 4096, gpuLayers: null);
        Assert.AreEqual(4096, overridden.ContextLength, "the command line must win");
        Assert.AreEqual(20, overridden.GpuLayers, "the profile must survive where nothing overrode it");

        var untouched = ProfileApplication.WithOverrides(new ModelLoadOptions(), null, null);
        Assert.IsNull(untouched.ContextLength, "nothing set means the backend decides");
        Assert.IsNull(untouched.GpuLayers);
    }

    [TestMethod]
    public void KeepsEverythingElseAboutTheRequest()
    {
        var tools = new[] { new ToolDefinition("run", "Runs it", "{}") };
        var result = ProfileApplication.Apply(
            Profile(system: "You review C#."),
            new InferenceRequest(
                [ChatMessage.FromText(ChatRole.User, "Go.")],
                Tools: tools,
                Constraint: new OutputConstraint.Json()));

        CollectionAssert.AreEqual(tools, result.Tools!.ToArray());
        Assert.IsInstanceOfType<OutputConstraint.Json>(result.Constraint);
    }

    [TestMethod]
    public void ValidatePurpose_RejectsPromptBearingProfilesOnEmbedAndRerankButAllowsLoadOnly()
    {
        var gguf = new LocatedModel(
            new ModelId { Name = "hf:owner/repo:Q4_K_M", Digest = "sha256:" + new string('a', 64) },
            new ModelArtifacts(@"C:\models\m.gguf"));

        var promptProfile = Profile(system: "You are a coder.");
        var prefixProfile = Profile(prefix: [ChatMessage.FromText(ChatRole.User, "hi")]);
        var loadOnlyProfile = Profile();

        Assert.IsNull(new InferenceTarget(gguf, promptProfile).ValidatePurpose(WorkerPurpose.Generate));
        Assert.IsNotNull(new InferenceTarget(gguf, promptProfile).ValidatePurpose(WorkerPurpose.Embed));
        Assert.IsNotNull(new InferenceTarget(gguf, promptProfile).ValidatePurpose(WorkerPurpose.Rerank));
        Assert.IsNotNull(new InferenceTarget(gguf, prefixProfile).ValidatePurpose(WorkerPurpose.Embed));
        Assert.IsNotNull(new InferenceTarget(gguf, prefixProfile).ValidatePurpose(WorkerPurpose.Rerank));

        Assert.IsNull(new InferenceTarget(gguf, loadOnlyProfile).ValidatePurpose(WorkerPurpose.Embed));
        Assert.IsNull(new InferenceTarget(gguf, loadOnlyProfile).ValidatePurpose(WorkerPurpose.Rerank));
    }
}
