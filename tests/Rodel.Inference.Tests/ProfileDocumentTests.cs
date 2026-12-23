// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;

namespace Rodel.Inference.Tests;

/// <summary>
/// The profile document format, pinned against the ways prose and structure collide.
/// </summary>
/// <remarks>
/// The separator is an ordinary Markdown heading, which means the document can contain the text
/// <c>## user</c> without meaning it. Fenced content is the realistic case — somebody showing what
/// the format looks like — and it is the one a scanner that matched lines would get wrong.
/// </remarks>
[TestClass]
public sealed class ProfileDocumentTests
{
    private static InferenceProfile Parse(string text)
    {
        Assert.IsTrue(
            ProfileDocument.TryParse("coder", text, out var profile, out var error),
            error?.Describe("coder.profile.md"));
        return profile;
    }

    private static ProfileParseError Refuse(string text)
    {
        Assert.IsFalse(
            ProfileDocument.TryParse("coder", text, out _, out var error),
            "the document was expected to be refused");
        return error;
    }

    private static string TextOf(ChatMessage message) =>
        string.Concat(message.Content.OfType<ContentPart.Text>().Select(part => part.Value));

    [TestMethod]
    public void ReadsSettingsSystemPromptAndPrefix()
    {
        var profile = Parse(
            """
            ---
            model: hf:unsloth/Qwen3.6-27B-GGUF:Q4_K_M
            description: Reviews C#
            ctx: 32768
            temperature: 0.2
            ---

            You review C# for correctness, not style.

            ## user

            Review this.

            ## assistant

            Nothing is wrong.
            """);

        Assert.AreEqual("hf:unsloth/Qwen3.6-27B-GGUF:Q4_K_M", profile.Model);
        Assert.AreEqual("Reviews C#", profile.Description);
        Assert.AreEqual(32768, profile.Load.ContextLength);
        Assert.AreEqual(0.2f, profile.Sampling!.Temperature);
        Assert.AreEqual("You review C# for correctness, not style.", profile.System);
        Assert.AreEqual(2, profile.Messages.Count);
        Assert.AreEqual(ChatRole.User, profile.Messages[0].Role);
        Assert.AreEqual("Review this.", TextOf(profile.Messages[0]));
        Assert.AreEqual(ChatRole.Assistant, profile.Messages[1].Role);
        Assert.AreEqual("Nothing is wrong.", TextOf(profile.Messages[1]));
    }

    /// <summary>
    /// The case the whole choice of format turns on: a prompt that shows what a transcript looks
    /// like contains the separator, and must not be split by it.
    /// </summary>
    [TestMethod]
    public void AHeadingInsideAFenceIsContent()
    {
        var profile = Parse(
            """
            ---
            model: hf:owner/repo:Q4_K_M
            ---

            Answer in this shape:

            ```
            ## user
            the question

            ## assistant
            the answer
            ```

            Never deviate from it.
            """);

        Assert.AreEqual(0, profile.Messages.Count, "the fenced headings were treated as separators");
        StringAssert.Contains(profile.System!, "## user");
        StringAssert.Contains(profile.System!, "Never deviate from it.");
    }

    /// <summary>
    /// A longer fence holds a shorter one, so the format can document itself. Without the length
    /// rule the inner fence would close the outer block and the rest would be read as headings.
    /// </summary>
    [TestMethod]
    public void ALongerFenceHoldsAShorterOne()
    {
        var profile = Parse(
            """"
            ---
            model: hf:owner/repo:Q4_K_M
            ---

            Wrap examples like this:

            `````
            ```csharp
            var x = 1;
            ```

            ## user
            still inside
            `````

            Done.
            """");

        Assert.AreEqual(0, profile.Messages.Count);
        StringAssert.Contains(profile.System!, "still inside");
        StringAssert.Contains(profile.System!, "Done.");
    }

    [TestMethod]
    public void ABackslashEscapesAHeadingAndDoesNotSurviveIntoThePrompt()
    {
        var profile = Parse(
            """
            ---
            model: hf:owner/repo:Q4_K_M
            ---

            The marker is written:

            \## user

            and that is all.
            """);

        Assert.AreEqual(0, profile.Messages.Count);
        StringAssert.Contains(profile.System!, "## user");
        Assert.IsFalse(profile.System!.Contains('\\', StringComparison.Ordinal), profile.System);
    }

    [TestMethod]
    public void AnIndentedHeadingIsContent()
    {
        var profile = Parse(
            """
            ---
            model: hf:owner/repo:Q4_K_M
            ---

            Example:

                ## user

            Done.
            """);

        Assert.AreEqual(0, profile.Messages.Count);
    }

    [TestMethod]
    public void OnlyLevelTwoUserAndAssistantHeadingsSeparate()
    {
        var profile = Parse(
            """
            ---
            model: hf:owner/repo:Q4_K_M
            ---

            ## Rules

            Be brief.

            ### user

            Not a separator either.

            ## user

            Now it is.
            """);

        Assert.AreEqual(1, profile.Messages.Count);
        StringAssert.Contains(profile.System!, "## Rules");
        StringAssert.Contains(profile.System!, "### user");
        Assert.AreEqual("Now it is.", TextOf(profile.Messages[0]));
    }

    [TestMethod]
    public void ARoleHeadingIsRecognisedWhateverItsCase()
    {
        var profile = Parse(
            """
            ---
            model: hf:owner/repo:Q4_K_M
            ---

            ## User

            Ask.

            ## Assistant

            Answer.
            """);

        Assert.AreEqual(2, profile.Messages.Count);
    }

    [TestMethod]
    public void AModelReferenceKeepsItsColons()
    {
        var profile = Parse(
            """
            ---
            model: hf:unsloth/Qwen3.6-27B-GGUF:Q4_K_M
            ---
            Be brief.
            """);

        Assert.AreEqual("hf:unsloth/Qwen3.6-27B-GGUF:Q4_K_M", profile.Model);
    }

    [TestMethod]
    public void ADocumentWithNoBodyHasNoSystemPrompt()
    {
        var profile = Parse(
            """
            ---
            model: hf:owner/repo:Q4_K_M
            ---
            """);

        Assert.IsNull(profile.System);
        Assert.AreEqual(0, profile.Messages.Count);
        Assert.IsNull(profile.Sampling);
    }

    [TestMethod]
    public void CarriageReturnsAreNotPartOfThePrompt()
    {
        var profile = Parse(
            "---\r\nmodel: hf:owner/repo:Q4_K_M\r\n---\r\n\r\nBe brief.\r\n\r\n## user\r\n\r\nHello.\r\n");

        Assert.AreEqual("Be brief.", profile.System);
        Assert.AreEqual("Hello.", TextOf(profile.Messages[0]));
    }

    [TestMethod]
    public void ReadsEveryKeepAliveSpelling()
    {
        Assert.AreEqual(TimeSpan.FromSeconds(30), KeepAlive("30s"));
        Assert.AreEqual(TimeSpan.FromMinutes(30), KeepAlive("30m"));
        Assert.AreEqual(TimeSpan.FromHours(2), KeepAlive("2h"));
        Assert.AreEqual(TimeSpan.Zero, KeepAlive("0"));
        Assert.AreEqual(Timeout.InfiniteTimeSpan, KeepAlive("forever"));

        static TimeSpan KeepAlive(string value) =>
            Parse($"---\nmodel: hf:owner/repo:Q4_K_M\nkeepAlive: {value}\n---\n").Load.KeepAlive;
    }

    [TestMethod]
    public void ReadsACacheWidthAndAStopList()
    {
        var profile = Parse(
            """
            ---
            model: hf:owner/repo:Q4_K_M
            kvCache: q8_0
            stop: ["</review>", "END"]
            ---
            """);

        Assert.AreEqual(KvCacheType.Q8_0, profile.Load.KvCacheType);
        CollectionAssert.AreEqual(
            new[] { "</review>", "END" },
            profile.Sampling!.StopSequences.ToArray());
    }

    [TestMethod]
    public void RefusesAnUnknownSettingAndNamesTheLine()
    {
        var error = Refuse(
            """
            ---
            model: hf:owner/repo:Q4_K_M
            temperture: 0.2
            ---
            """);

        Assert.AreEqual(3, error.Line);
        StringAssert.Contains(error.Message, "temperture");
        StringAssert.Contains(error.Message, "temperature");
    }

    [TestMethod]
    public void RefusesADocumentWithNoFrontMatter()
    {
        var error = Refuse("Be brief.\n\n## user\n\nHello.\n");

        StringAssert.Contains(error.Message, "front matter");
    }

    [TestMethod]
    public void RefusesADocumentThatNamesNoModel()
    {
        var error = Refuse("---\ntemperature: 0.2\n---\n");

        StringAssert.Contains(error.Message, "model");
    }

    [TestMethod]
    public void RefusesAnUnclosedFrontMatterBlock()
    {
        var error = Refuse("---\nmodel: hf:owner/repo:Q4_K_M\n\nBe brief.\n");

        StringAssert.Contains(error.Message, "not closed");
    }

    [TestMethod]
    public void RefusesASettingGivenTwice()
    {
        var error = Refuse("---\nmodel: a\nctx: 1024\nctx: 2048\n---\n");

        Assert.AreEqual(4, error.Line);
        StringAssert.Contains(error.Message, "more than once");
    }

    /// <summary>
    /// Refused rather than read as prose: somebody who knows the three roles will write this, and
    /// treating it as text would silently append the content to whatever message preceded it.
    /// </summary>
    [TestMethod]
    public void RefusesASystemHeadingAndSaysWhereTheSystemPromptGoes()
    {
        var error = Refuse(
            """
            ---
            model: hf:owner/repo:Q4_K_M
            ---

            ## system

            Be brief.
            """);

        StringAssert.Contains(error.Message, "body above the first message");
    }

    [TestMethod]
    public void RefusesAToolHeading()
    {
        var error = Refuse("---\nmodel: a\n---\n\n## tool\n\n{}\n");

        StringAssert.Contains(error.Message, "tool result");
    }

    [TestMethod]
    public void RefusesTwoMessagesOfTheSameRoleInARow()
    {
        var error = Refuse(
            """
            ---
            model: hf:owner/repo:Q4_K_M
            ---

            ## user

            One.

            ## user

            Two.
            """);

        StringAssert.Contains(error.Message, "in a row");
    }

    [TestMethod]
    public void RefusesAnEmptyMessage()
    {
        var error = Refuse("---\nmodel: a\n---\n\n## user\n\n## assistant\n\nAnswer.\n");

        StringAssert.Contains(error.Message, "empty");
    }

    [TestMethod]
    public void RefusesAnUnclosedFence()
    {
        var error = Refuse("---\nmodel: a\n---\n\n```\nunterminated\n");

        StringAssert.Contains(error.Message, "not closed");
    }

    [TestMethod]
    public void RefusesAValueThatIsNotANumber()
    {
        StringAssert.Contains(Refuse("---\nmodel: a\nctx: lots\n---\n").Message, "whole number");
        StringAssert.Contains(Refuse("---\nmodel: a\ntemperature: warm\n---\n").Message, "number");
        StringAssert.Contains(Refuse("---\nmodel: a\nkvCache: q3\n---\n").Message, "cache width");
        StringAssert.Contains(Refuse("---\nmodel: a\nkeepAlive: soon\n---\n").Message, "duration");
    }

    [TestMethod]
    public void RefusesAContextLengthOfZero()
    {
        StringAssert.Contains(Refuse("---\nmodel: a\nctx: 0\n---\n").Message, "at least 1");
    }

    [TestMethod]
    [DataRow("1e308h")]
    [DataRow("999999999999h")]
    [DataRow("2000h")]
    [DataRow("5000000s")]
    public void RefusesKeepAliveOverflowAndExceedingTimerBoundWithoutThrowing(string duration)
    {
        var error = Refuse($"---\nmodel: hf:owner/repo:Q4_K_M\nkeepAlive: {duration}\n---\n");

        Assert.AreEqual(3, error.Line);
        StringAssert.Contains(error.Message, "forever");
    }

    [TestMethod]
    public void PreservesWhitespaceInsideQuotedStopSequences()
    {
        var profile = Parse(
            """
            ---
            model: hf:owner/repo:Q4_K_M
            stop: ["  ", " END ", "\nUser: "]
            ---
            """);

        CollectionAssert.AreEqual(
            new[] { "  ", " END ", "\nUser: " },
            profile.Sampling!.StopSequences.ToArray());
    }

    [TestMethod]
    [DataRow("stop: [\"</review>\", \"END]", 3)]
    [DataRow("stop: [END\", \"STOP\"]", 3)]
    [DataRow("stop: ['a\", \"b\"]", 3)]
    [DataRow("description: \"unterminated", 3)]
    public void RejectsUnmatchedQuotesWithExactLineDiagnostics(string lineText, int expectedLine)
    {
        var error = Refuse($"---\nmodel: hf:owner/repo:Q4_K_M\n{lineText}\n---\n");

        Assert.AreEqual(expectedLine, error.Line);
        StringAssert.Contains(error.Message.ToLowerInvariant(), "quote");
    }

    [TestMethod]
    public async Task ProfileStore_ListAsync_IsolatesPerFileIoFailuresWithoutBreakingSiblings()
    {
        var root = Path.Combine(Path.GetTempPath(), "rin-profiles-" + Guid.NewGuid().ToString("N"));
        var store = new ProfileStore(root);
        Directory.CreateDirectory(store.Root);
        try
        {
            await File.WriteAllTextAsync(
                store.GetPath("healthy"),
                "---\nmodel: hf:owner/repo:Q4_K_M\n---\nBe concise.\n");

            var lockedPath = store.GetPath("locked");
            await File.WriteAllTextAsync(
                lockedPath,
                "---\nmodel: hf:owner/repo:Q4_K_M\n---\nLocked.\n");

            using var exclusive = new FileStream(lockedPath, FileMode.Open, FileAccess.ReadWrite, FileShare.None);

            var (profiles, broken) = await store.ListAsync();

            Assert.AreEqual(1, profiles.Count);
            Assert.AreEqual("healthy", profiles[0].Name);
            Assert.AreEqual(1, broken.Count);
            Assert.AreEqual("locked", broken[0].Name);
            StringAssert.Contains(broken[0].Error.Message, "Could not read profile file");
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }
}
