// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Microsoft.Extensions.AI;
using Rodel.Inference.Runtime.LlamaCpp;
using Rodel.Inference.Server;
using System.Text;
using System.Text.Json;
using ChatMessage = Rodel.Inference.ChatMessage;
using ChatRole = Rodel.Inference.ChatRole;

namespace Rodel.Inference.Tests;

/// <summary>
/// The rules for media a caller attached: which forms are read, which are refused, and what
/// actually reaches the worker.
/// </summary>
/// <remarks>
/// The defect these pin was not a missing feature. The projector was downloaded, the capability was
/// advertised and the image was discarded on the way to the model, so the answer described a
/// picture that had never been sent.
/// </remarks>
[TestClass]
public sealed class MediaContentTests
{
    private static readonly byte[] Pixel = [0x00, 0x01, 0x02, 0x03];

    private static string DataUri(string mediaType = "image/png") =>
        $"data:{mediaType};base64,{Convert.ToBase64String(Pixel)}";

    // ---- What is accepted ---------------------------------------------------------------------

    [TestMethod]
    public void TryReadImageUrl_AcceptsADataUri()
    {
        Assert.IsTrue(MediaContent.TryReadImageUrl(DataUri(), out var image, out var rejection));

        Assert.IsNull(rejection);
        Assert.AreEqual("image/png", image.MediaType);
        CollectionAssert.AreEqual(Pixel, image.Data.ToArray());
    }

    [TestMethod]
    [DataRow("image/jpeg")]
    [DataRow("image/png")]
    [DataRow("image/gif")]
    [DataRow("image/webp")]
    public void TryReadImageUrl_AcceptsEveryTypeBothVendorsDocument(string mediaType)
    {
        // OpenAI and Anthropic publish the same four, so there is nothing to reconcile between the
        // surfaces and no reason for one of them to accept more than another.
        Assert.IsTrue(MediaContent.TryReadImageUrl(DataUri(mediaType), out var image, out _));
        Assert.AreEqual(mediaType, image.MediaType);
    }

    [TestMethod]
    public void TryReadImageUrl_AcceptsAMediaTypeCarryingParameters()
    {
        Assert.IsTrue(MediaContent.TryReadImageUrl(
            $"data:image/png;charset=utf-8;base64,{Convert.ToBase64String(Pixel)}",
            out var image,
            out _));

        Assert.AreEqual("image/png", image.MediaType);
    }

    [TestMethod]
    public void TryReadImageUrl_AcceptsAPayloadAClientWrapped()
    {
        // Whitespace is legal in base64 as transmitted and illegal to the strict decoder. A client
        // that line-wrapped its payload has not sent anything wrong.
        var wrapped = "  " + Convert.ToBase64String(Pixel) + "\n";

        Assert.IsTrue(MediaContent.TryReadImageUrl($"data:image/png;base64,{wrapped}", out var image, out _));
        CollectionAssert.AreEqual(Pixel, image.Data.ToArray());
    }

    [TestMethod]
    public void TryReadImageUrl_DecodesLargeDataUriWithoutExtraBase64SubstringCopy()
    {
        var raw = new byte[192 * 1024];
        for (var i = 0; i < raw.Length; i++)
        {
            raw[i] = (byte)(i & 0xFF);
        }

        var uri = "data:image/png;charset=utf-8;base64, " + Convert.ToBase64String(raw) + "\n";

        // Warm up once before measuring thread allocations.
        Assert.IsTrue(MediaContent.TryReadImageUrl(uri, out var warmup, out _));
        Assert.AreEqual(raw.Length, warmup.Data.Length);

        var before = GC.GetAllocatedBytesForCurrentThread();
        Assert.IsTrue(MediaContent.TryReadImageUrl(uri, out var image, out var rejection));
        var allocated = GC.GetAllocatedBytesForCurrentThread() - before;

        Assert.IsNull(rejection);
        Assert.AreEqual("image/png", image.MediaType);
        CollectionAssert.AreEqual(raw, image.Data.ToArray());

        // A substring copy of the 256K-char base64 payload alone would allocate > 512 KB (UTF-16).
        // Span-based decoding allocates only the decoded output buffer (~192 KB) plus tiny record overhead.
        Assert.IsLessThan(raw.Length + (32 * 1024), allocated, $"Allocated {allocated:N0} bytes for {raw.Length:N0}-byte payload.");
    }

    [TestMethod]
    public void TryReadImageUrl_RefusesWhitespaceOnlyBase64Payload()
    {
        Assert.IsFalse(MediaContent.TryReadImageUrl("data:image/png;base64,   \r\n  ", out _, out var rejection));
        StringAssert.Contains(rejection, "no data");
    }

    // ---- What is refused ----------------------------------------------------------------------

    [TestMethod]
    [DataRow("https://example.com/cat.png")]
    [DataRow("http://example.com/cat.png")]
    public void TryReadImageUrl_RefusesARemoteUrlRatherThanFetchingIt(string url)
    {
        // llama-server downloads whatever URL it is given, with no switch to stop it, so forwarding
        // one would make this machine issue a request the caller chose. That is the SSRF vLLM
        // shipped as GHSA-3f6c-7fw2-ppm4 and llama-cpp-python still carries.
        Assert.IsFalse(MediaContent.TryReadImageUrl(url, out _, out var rejection));
        StringAssert.Contains(rejection, "not fetched by this server");
        StringAssert.Contains(rejection, "data:image/png;base64");
    }

    [TestMethod]
    public void TryReadImageUrl_RefusesAFileUrl()
    {
        Assert.IsFalse(MediaContent.TryReadImageUrl("file:///C:/Windows/win.ini", out _, out var rejection));
        StringAssert.Contains(rejection, "not read by this server");
    }

    [TestMethod]
    public void TryReadImageUrl_RefusesAnUnsupportedMediaTypeAndSaysWhichAreAccepted()
    {
        Assert.IsFalse(MediaContent.TryReadImageUrl(DataUri("image/bmp"), out _, out var rejection));
        StringAssert.Contains(rejection, "image/bmp");
        StringAssert.Contains(rejection, "image/jpeg, image/png, image/gif, image/webp");
    }

    [TestMethod]
    public void TryReadImageUrl_RefusesAUriThatIsNotBase64Encoded()
    {
        Assert.IsFalse(MediaContent.TryReadImageUrl("data:image/png,notbase64", out _, out var rejection));
        StringAssert.Contains(rejection, "base64");
    }

    [TestMethod]
    public void TryReadImageUrl_RefusesAPayloadThatIsNotBase64()
    {
        Assert.IsFalse(MediaContent.TryReadImageUrl("data:image/png;base64,!!!!", out _, out var rejection));
        StringAssert.Contains(rejection, "not valid base64");
    }

    [TestMethod]
    public void TryReadImageUrl_RefusesAnEmptyUrl()
    {
        Assert.IsFalse(MediaContent.TryReadImageUrl(null, out _, out var rejection));
        StringAssert.Contains(rejection, "data URI");
    }

    // ---- Audio --------------------------------------------------------------------------------

    [TestMethod]
    [DataRow("wav", "audio/wav")]
    [DataRow("mp3", "audio/mpeg")]
    public void TryReadInputAudio_MapsTheContainerOntoAMediaType(string format, string expected)
    {
        Assert.IsTrue(MediaContent.TryReadInputAudio(
            format,
            Convert.ToBase64String(Pixel),
            out var audio,
            out _));

        Assert.AreEqual(expected, audio.MediaType);
    }

    [TestMethod]
    public void TryReadInputAudio_RefusesAContainerItCannotName()
    {
        Assert.IsFalse(MediaContent.TryReadInputAudio(
            "flac",
            Convert.ToBase64String(Pixel),
            out _,
            out var rejection));

        StringAssert.Contains(rejection, "wav, mp3");
    }

    // ---- What reaches the worker --------------------------------------------------------------

    private static string Serialize(InferenceRequest request)
    {
        var dto = LlamaServerWorker.BuildRequest(request);
        return JsonSerializer.Serialize(dto, LlamaServerRequestContext.Default.ChatRequestDto);
    }

    [TestMethod]
    public void BuildRequest_KeepsATextOnlyMessageAsAString()
    {
        // The shape every request produced before media existed. Emitting an array unconditionally
        // would change the bytes of every text conversation for the benefit of the few with images.
        var json = Serialize(new InferenceRequest([ChatMessage.FromText(ChatRole.User, "hello")]));

        StringAssert.Contains(json, "\"content\":\"hello\"");
    }

    [TestMethod]
    public void BuildRequest_SendsAnImageAsADataUriInOrder()
    {
        var json = Serialize(new InferenceRequest(
        [
            new ChatMessage(
                ChatRole.User,
                [
                    new ContentPart.Text("what is this"),
                    new ContentPart.Image(Pixel, "image/png"),
                ]),
        ]));

        var expected = "\"content\":[{\"type\":\"text\",\"text\":\"what is this\"},"
            + "{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,"
            + Convert.ToBase64String(Pixel)
            + "\"}}]";

        StringAssert.Contains(json, expected);
    }

    [TestMethod]
    public void BuildRequest_PreservesThePositionOfAnImageBetweenTwoPiecesOfText()
    {
        // Where a picture sits relative to the words around it is part of the question, so the
        // parts travel in the caller's order rather than grouped by kind.
        var json = Serialize(new InferenceRequest(
        [
            new ChatMessage(
                ChatRole.User,
                [
                    new ContentPart.Text("before"),
                    new ContentPart.Image(Pixel, "image/png"),
                    new ContentPart.Text("after"),
                ]),
        ]));

        var image = json.IndexOf("image_url", StringComparison.Ordinal);
        var before = json.IndexOf("before", StringComparison.Ordinal);
        var after = json.IndexOf("after", StringComparison.Ordinal);

        Assert.IsTrue(before < image && image < after, json);
    }

    [TestMethod]
    public void BuildRequest_SendsAudioWithTheContainerTheShapeAsksFor()
    {
        var json = Serialize(new InferenceRequest(
        [
            new ChatMessage(ChatRole.User, [new ContentPart.Audio(Pixel, "audio/mpeg")]),
        ]));

        StringAssert.Contains(json, "\"type\":\"input_audio\"");
        StringAssert.Contains(json, "\"format\":\"mp3\"");
    }

    // ---- The Chat Completions surface ---------------------------------------------------------

    private static (InferenceRequest? Request, string? Rejection) ReadChat(string contentJson)
    {
        var body = JsonSerializer.Deserialize(
            "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":" + contentJson + "}]}",
            OpenAiJson.Request)!;

        return OpenAiChatTranslator.ToInferenceRequest(body);
    }

    [TestMethod]
    public void ToInferenceRequest_ReadsAnImageUrlObject()
    {
        var (request, rejection) = ReadChat(
            "[{\"type\":\"text\",\"text\":\"hi\"},"
            + "{\"type\":\"image_url\",\"image_url\":{\"url\":\"" + DataUri() + "\",\"detail\":\"high\"}}]");

        Assert.IsNull(rejection);
        Assert.AreEqual(1, request!.Messages[0].Content.OfType<ContentPart.Image>().Count());
    }

    [TestMethod]
    public void ToInferenceRequest_AcceptsAnUnknownDetailValue()
    {
        // `original` was added after `auto`, `low` and `high`, so refusing what is not recognised
        // would reject a field OpenAI has already extended once. It is read and ignored: llama.cpp
        // has no equivalent.
        var (request, rejection) = ReadChat(
            "[{\"type\":\"image_url\",\"image_url\":{\"url\":\"" + DataUri() + "\",\"detail\":\"original\"}}]");

        Assert.IsNull(rejection);
        Assert.IsNotNull(request);
    }

    [TestMethod]
    public void ToInferenceRequest_ReadsAnInputAudioPart()
    {
        var (request, rejection) = ReadChat(
            "[{\"type\":\"input_audio\",\"input_audio\":{\"data\":\""
            + Convert.ToBase64String(Pixel) + "\",\"format\":\"wav\"}}]");

        Assert.IsNull(rejection);
        Assert.AreEqual(1, request!.Messages[0].Content.OfType<ContentPart.Audio>().Count());
    }

    [TestMethod]
    public void ToInferenceRequest_RefusesAContentPartItDoesNotUnderstand()
    {
        // The rule this replaced kept the parts carrying a `text` property and dropped the rest, so
        // an image vanished and the model answered anyway.
        var (request, rejection) = ReadChat("[{\"type\":\"video_url\",\"video_url\":{\"url\":\"x\"}}]");

        Assert.IsNull(request);
        StringAssert.Contains(rejection, "'video_url' content parts are not supported");
    }

    [TestMethod]
    public void ToInferenceRequest_RefusesARemoteImageUrlOnTheChatSurface()
    {
        var (request, rejection) = ReadChat(
            "[{\"type\":\"image_url\",\"image_url\":{\"url\":\"https://example.com/a.png\"}}]");

        Assert.IsNull(request);
        StringAssert.Contains(rejection, "not fetched by this server");
    }

    // ---- The Responses surface ----------------------------------------------------------------

    [TestMethod]
    public void Responses_ReadsAnInputImageWhoseUrlIsAFlatString()
    {
        // The divergence that makes these two separate readers: Chat Completions nests the URL in
        // an object under the same field name, and reading one the other's way finds nothing.
        var body = JsonSerializer.Deserialize(
            "{\"model\":\"m\",\"input\":[{\"type\":\"message\",\"role\":\"user\",\"content\":"
            + "[{\"type\":\"input_image\",\"image_url\":\"" + DataUri() + "\",\"detail\":\"auto\"}]}]}",
            ResponsesJson.Request)!;

        var (request, _, rejection) = ResponsesTranslator.ToInferenceRequest(body, "resp_test", 0);

        Assert.IsNull(rejection);
        Assert.AreEqual(1, request!.Messages[0].Content.OfType<ContentPart.Image>().Count());
    }

    // ---- The client package -------------------------------------------------------------------

    [TestMethod]
    public void MicrosoftExtensionsAi_CarriesADataContentImageThrough()
    {
        // Without this the adapter can only ever build text, so an application that attached an
        // image through Microsoft.Extensions.AI would have it dropped before the engine saw it.
        var message = new Microsoft.Extensions.AI.ChatMessage(
            Microsoft.Extensions.AI.ChatRole.User,
            [
                new TextContent("what is this"),
                new DataContent(Pixel, "image/png"),
            ]);

        var request = ChatRequestTranslator.ToRequest([message], options: null);

        var image = request.Messages[0].Content.OfType<ContentPart.Image>().Single();
        Assert.AreEqual("image/png", image.MediaType);
        CollectionAssert.AreEqual(Pixel, image.Data.ToArray());
    }

    [TestMethod]
    public void MicrosoftExtensionsAi_KeepsTextBeforeAndAfterAnImageInOrder()
    {
        var message = new Microsoft.Extensions.AI.ChatMessage(
            Microsoft.Extensions.AI.ChatRole.User,
            [
                new TextContent("before"),
                new DataContent(Pixel, "image/png"),
                new TextContent("after"),
            ]);

        var parts = ChatRequestTranslator.ToRequest([message], options: null).Messages[0].Content;

        Assert.AreEqual(3, parts.Count);
        Assert.IsInstanceOfType<ContentPart.Text>(parts[0]);
        Assert.IsInstanceOfType<ContentPart.Image>(parts[1]);
        Assert.IsInstanceOfType<ContentPart.Text>(parts[2]);
    }
}
