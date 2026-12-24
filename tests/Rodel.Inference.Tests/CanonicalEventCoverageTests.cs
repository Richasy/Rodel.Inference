// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Server;

namespace Rodel.Inference.Tests;

/// <summary>
/// Pins that every kind of canonical event reaches all three wire surfaces.
/// </summary>
/// <remarks>
/// <para>
/// The canonical stream is the one thing all three protocol translators share, and it is the one
/// place a change reaches all of them at once. A new <see cref="InferenceEvent"/> variant that a
/// translator does not handle produces no frame and no error — the client sees a stream that simply
/// omits part of the answer, which is the shape of a defect nobody reports as a defect.
/// </para>
/// <para>
/// This is deliberately not a byte assertion: the three translators render the same event
/// differently on purpose (ADR 0005, ADR 0007), and the per-surface bytes are pinned in their own
/// test files. What is asserted here is only that nothing is silently dropped, and the enumeration
/// is by reflection so a variant added to <c>Abstractions</c> fails here until it is considered.
/// </para>
/// </remarks>
[TestClass]
public sealed class CanonicalEventCoverageTests
{
    private const string Id = "resp-coverage";
    private const string Model = "qwen3:0.6b";
    private const long Created = 1785035376;

    /// <summary>
    /// One instance of every concrete event, and the reason it is expected to reach the wire.
    /// </summary>
    /// <remarks>
    /// <see cref="InferenceEvent.ToolCallCompleted"/> is the one variant that legitimately renders
    /// nothing on its own: Chat Completions has no "call complete" frame, so the translators
    /// finalize a call at the terminal event instead. It is listed here so the reflection check
    /// below still knows about it.
    /// </remarks>
    private static readonly Dictionary<Type, (InferenceEvent Event, bool RendersAlone)> Vocabulary =
        Describe(
            (new InferenceEvent.TextDelta("hello"), true),
            (new InferenceEvent.ReasoningDelta("thinking"), true),
            (new InferenceEvent.ToolCallStarted("call_1", 0, "get_weather"), true),
            (new InferenceEvent.ToolCallArgumentsDelta("call_1", "{\"city\":"), true),
            (new InferenceEvent.ToolCallCompleted("call_1"), false),
            (new InferenceEvent.UsageReported(new InferenceUsage(3, 4)), false),
            (new InferenceEvent.Completed(InferenceFinishReason.Stop, new InferenceUsage(3, 4)), true),
            (new InferenceEvent.Failed(new InferenceError(InferenceErrorKind.Internal, "no.")), true));

    private static Dictionary<Type, (InferenceEvent Event, bool RendersAlone)> Describe(
        params (InferenceEvent Event, bool RendersAlone)[] entries)
    {
        var map = new Dictionary<Type, (InferenceEvent Event, bool RendersAlone)>();
        foreach (var entry in entries)
        {
            map[entry.Event.GetType()] = entry;
        }

        return map;
    }

    [TestMethod]
    public void TheVocabularyCoversEveryConcreteEvent()
    {
        var declared = typeof(InferenceEvent).Assembly
            .GetTypes()
            .Where(t => t.IsSealed && typeof(InferenceEvent).IsAssignableFrom(t))
            .Where(t => t != typeof(InferenceEvent.Started))
            .ToList();

        CollectionAssert.AreEquivalent(
            declared,
            Vocabulary.Keys.ToList(),
            "A canonical event was added or removed. Decide what each of the three surfaces should "
            + "render for it before this test is updated — a variant no translator handles is "
            + "silently dropped on the wire.");
    }

    [TestMethod]
    public async Task OpenAiChat_RendersEveryEventThatShould()
    {
        foreach (var (type, (evt, renders)) in Vocabulary)
        {
            var frames = await CollectAsync(
                OpenAiChatTranslator.ToStream(
                    Script([Started(), evt]),
                    Id,
                    Model,
                    Created,
                    includeUsage: true)).ConfigureAwait(false);

            AssertRendered(frames, type, renders, "chat completions");
        }
    }

    [TestMethod]
    public async Task AnthropicMessages_RendersEveryEventThatShould()
    {
        foreach (var (type, (evt, renders)) in Vocabulary)
        {
            var frames = await CollectAsync(
                AnthropicMessagesTranslator.ToStream(Script([Started(), evt]), Id, Model))
                .ConfigureAwait(false);

            AssertRendered(frames, type, renders, "anthropic messages");
        }
    }

    [TestMethod]
    public async Task Responses_RendersEveryEventThatShould()
    {
        var envelope = new ResponsesEnvelope { Id = Id, Model = Model, CreatedAt = Created };

        foreach (var (type, (evt, renders)) in Vocabulary)
        {
            var frames = await CollectAsync(
                ResponsesTranslator.ToStream(Script([Started(), evt]), envelope)).ConfigureAwait(false);

            AssertRendered(frames, type, renders, "responses");
        }
    }

    private static void AssertRendered(string[] frames, Type type, bool renders, string surface)
    {
        // Every surface opens its stream before the first event, so the opening frames are present
        // whatever follows. What distinguishes a handled event is a frame beyond that opening.
        var opening = OpeningFrames(surface);

        if (renders)
        {
            Assert.IsTrue(
                frames.Length > opening,
                $"{type.Name} produced nothing beyond the opening on the {surface} surface.");
            return;
        }

        Assert.IsTrue(frames.Length >= opening, $"{type.Name} broke the {surface} opening.");
    }

    private static int OpeningFrames(string surface) => surface switch
    {
        // A role-only delta.
        "chat completions" => 1,

        // message_start.
        "anthropic messages" => 1,

        // response.created and response.in_progress.
        "responses" => 2,
        _ => throw new ArgumentOutOfRangeException(nameof(surface)),
    };

    private static async Task<string[]> CollectAsync(IAsyncEnumerable<string> frames)
    {
        var collected = new List<string>();
        await foreach (var frame in frames.ConfigureAwait(false))
        {
            collected.Add(frame);
        }

        return [.. collected];
    }

    private static async IAsyncEnumerable<InferenceEvent> Script(IEnumerable<InferenceEvent> events)
    {
        foreach (var evt in events)
        {
            yield return evt;
            await Task.Yield();
        }
    }

    private static InferenceEvent.Started Started()
        => new(Id, new ModelId { Name = Model }, DateTimeOffset.FromUnixTimeSeconds(Created));
}
