// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Microsoft.Extensions.AI;
using Rodel.Inference.Core;
using System.Net;
using System.Text;

namespace Rodel.Inference.Tests;

#pragma warning disable MEAI001

[TestClass]
public sealed class InferenceTextToSpeechClientTests
{
    private const string Model = "hf:Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice";

    [TestMethod]
    public async Task GetAudioAsync_MapsMicrosoftOptionsAndReturnsAudioContent()
    {
        var session = new ScriptedSession();
        using ITextToSpeechClient client = new InferenceTextToSpeechClient(session, Model);
        var options = new TextToSpeechOptions
        {
            VoiceId = "Vivian",
            Language = "English",
            AudioFormat = "wav",
            AdditionalProperties = new AdditionalPropertiesDictionary
            {
                ["instructions"] = "Very happy.",
                ["seed"] = 42UL,
                ["temperature"] = 0.7F,
            },
        };

        var response = await client.GetAudioAsync("Hello.", options);

        var request = session.ReceivedSpeech.Single();
        Assert.AreEqual("Vivian", request.Voice);
        Assert.AreEqual("English", request.Language);
        Assert.AreEqual("Very happy.", request.Instructions);
        Assert.AreEqual(42UL, request.Options!.Seed);
        Assert.AreEqual(0.7F, request.Options.Temperature);

        var audio = response.Contents.OfType<DataContent>().Single();
        Assert.AreEqual("audio/wav", audio.MediaType);
        Assert.IsTrue(audio.Data.Span.StartsWith("RIFF"u8));
        Assert.AreEqual(0.5, response.AdditionalProperties!["real_time_factor"]);
    }

    [TestMethod]
    public async Task GetStreamingAudioAsync_ReturnsStandardUpdatesOnlyAfterTheCompleteWave()
    {
        var session = new ScriptedSession();
        using ITextToSpeechClient client = new InferenceTextToSpeechClient(session, Model);
        var updates = new List<TextToSpeechResponseUpdate>();

        await foreach (var update in client.GetStreamingAudioAsync(
            "Hello.",
            new TextToSpeechOptions { VoiceId = "Vivian" }))
        {
            updates.Add(update);
        }

        Assert.HasCount(1, updates);
        Assert.AreEqual(TextToSpeechResponseUpdateKind.AudioUpdated, updates[0].Kind);
    }

    [TestMethod]
    public async Task GetAudioAsync_RefusesAnUnsupportedSpeed()
    {
        using ITextToSpeechClient client = new InferenceTextToSpeechClient(new ScriptedSession(), Model);

        await Assert.ThrowsExactlyAsync<NotSupportedException>(() =>
            client.GetAudioAsync("Hello.", new TextToSpeechOptions { VoiceId = "Vivian", Speed = 1.2F }));
    }

    [TestMethod]
    public void EmbeddedSession_RefusesModelSpecificOptionsBeforeScheduling()
    {
        var root = Path.Combine(Path.GetTempPath(), "rin-embedded-speech-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        File.WriteAllText(
            Path.Combine(root, "config.json"),
            """{"model_type":"qwen3_tts","tts_model_type":"custom_voice"}""");
        File.WriteAllText(
            Path.Combine(root, "generation_config.json"),
            """{"max_new_tokens":8192}""");
        var request = new SpeechSynthesisRequest("Hello.")
        {
            Options = new SpeechSynthesisOptions { MaxTokens = 8193 },
        };

        var failure = Assert.ThrowsExactly<ModelLoadException>(() =>
            EmbeddedSession.ValidateSpeechRequest(
                request,
                ModelArtifacts.AudioCppDirectory(root, "qwen3_tts")));

        Assert.AreEqual(InferenceErrorKind.InvalidRequest, failure.Error.Kind);
        Directory.Delete(root, recursive: true);
    }

    [TestMethod]
    public void EmbeddedSession_ClassifiesAnInvalidGenerationConfigAsLoadFailure()
    {
        var root = Path.Combine(Path.GetTempPath(), "rin-embedded-speech-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        File.WriteAllText(
            Path.Combine(root, "config.json"),
            """{"model_type":"qwen3_tts","tts_model_type":"custom_voice"}""");
        File.WriteAllText(Path.Combine(root, "generation_config.json"), "{not json");
        var request = new SpeechSynthesisRequest("Hello.")
        {
            Options = new SpeechSynthesisOptions { MaxTokens = 10 },
        };

        var failure = Assert.ThrowsExactly<ModelLoadException>(() =>
            EmbeddedSession.ValidateSpeechRequest(
                request,
                ModelArtifacts.AudioCppDirectory(root, "qwen3_tts")));

        Assert.AreEqual(InferenceErrorKind.ModelLoadFailed, failure.Error.Kind);
        Directory.Delete(root, recursive: true);
    }

    [TestMethod]
    public async Task ClientSession_RoundTripsTheSpeechWireShapeAndTimings()
    {
        var handler = new SpeechHandler();
        using var http = new HttpClient(handler);
        await using var session = ClientSession.Create(
            new Uri("http://127.0.0.1:11922/"),
            apiKey: null,
            http,
            ownsHttp: false);

        var result = await session.SynthesizeAsync(
            Model,
            new SpeechSynthesisRequest("Hello.")
            {
                Voice = "Vivian",
                Language = "English",
                Instructions = "Warm.",
                Options = new SpeechSynthesisOptions { Seed = 42 },
            });

        StringAssert.Contains(handler.Body, "\"model\":\"" + Model + "\"", StringComparison.Ordinal);
        StringAssert.Contains(handler.Body, "\"voice\":\"Vivian\"", StringComparison.Ordinal);
        StringAssert.Contains(handler.Body, "\"seed\":42", StringComparison.Ordinal);
        Assert.AreEqual(TimeSpan.FromSeconds(2), result.AudioDuration);
        Assert.AreEqual(TimeSpan.FromSeconds(1), result.GenerationDuration);
    }

    [TestMethod]
    public async Task ClientSession_ListModelsPropagatesAServiceFailure()
    {
        using var http = new HttpClient(new ModelsFailureHandler(HttpStatusCode.InternalServerError));
        await using var session = ClientSession.Create(
            new Uri("http://127.0.0.1:11922/"),
            apiKey: null,
            http,
            ownsHttp: false);

        var failure = await Assert.ThrowsExactlyAsync<ModelLoadException>(
            () => session.ListModelsAsync().AsTask());

        Assert.AreEqual(InferenceErrorKind.Internal, failure.Error.Kind);
        Assert.AreEqual("catalog failed", failure.Message);
    }

    [TestMethod]
    public async Task ClientSession_ListModelsDoesNotReportARouteFailureAsAMissingModel()
    {
        using var http = new HttpClient(new ModelsFailureHandler(HttpStatusCode.NotFound));
        await using var session = ClientSession.Create(
            new Uri("http://127.0.0.1:11922/"),
            apiKey: null,
            http,
            ownsHttp: false);

        var failure = await Assert.ThrowsExactlyAsync<ModelLoadException>(
            () => session.ListModelsAsync().AsTask());

        Assert.AreEqual(InferenceErrorKind.Internal, failure.Error.Kind);
    }

    [TestMethod]
    [DataRow(502)]
    [DataRow(503)]
    public async Task ClientSession_ListModelsClassifiesGatewayFailuresAsControlPlaneErrors(int status)
    {
        using var http = new HttpClient(new ModelsFailureHandler((HttpStatusCode)status));
        await using var session = ClientSession.Create(
            new Uri("http://127.0.0.1:11922/"),
            apiKey: null,
            http,
            ownsHttp: false);

        var failure = await Assert.ThrowsExactlyAsync<ModelLoadException>(
            () => session.ListModelsAsync().AsTask());

        Assert.AreEqual(InferenceErrorKind.Internal, failure.Error.Kind);
    }

    [TestMethod]
    public async Task ClientSession_ListModelsClassifiesMalformedJsonAsAControlPlaneError()
    {
        using var http = new HttpClient(new ModelsFailureHandler(HttpStatusCode.OK, "{not json"));
        await using var session = ClientSession.Create(
            new Uri("http://127.0.0.1:11922/"),
            apiKey: null,
            http,
            ownsHttp: false);

        var failure = await Assert.ThrowsExactlyAsync<ModelLoadException>(
            () => session.ListModelsAsync().AsTask());

        Assert.AreEqual(InferenceErrorKind.Internal, failure.Error.Kind);
        StringAssert.Contains(failure.Message, "invalid model listing");
    }

    [TestMethod]
    public async Task ClientSession_ListModelsRefusesMissingEntriesInsteadOfReportingAbsence()
    {
        foreach (var body in new[]
        {
            "{}",
            """{"data":null}""",
            """{"data":[null]}""",
            """{"data":[{}]}""",
            """{"data":[{"id":""}]}""",
            """{"data":[{"id":"short-name"}]}""",
        })
        {
            using var http = new HttpClient(new ModelsFailureHandler(HttpStatusCode.OK, body));
            await using var session = ClientSession.Create(
                new Uri("http://127.0.0.1:11922/"),
                apiKey: null,
                http,
                ownsHttp: false);

            var failure = await Assert.ThrowsExactlyAsync<ModelLoadException>(
                () => session.ListModelsAsync().AsTask());

            Assert.AreEqual(InferenceErrorKind.Internal, failure.Error.Kind, body);
        }
    }

    [TestMethod]
    public async Task ClientSession_ListModelsAcceptsAnEmptyDataArray()
    {
        using var http = new HttpClient(new ModelsFailureHandler(HttpStatusCode.OK, """{"data":[]}"""));
        await using var session = ClientSession.Create(
            new Uri("http://127.0.0.1:11922/"),
            apiKey: null,
            http,
            ownsHttp: false);

        Assert.IsEmpty(await session.ListModelsAsync());
    }

    [TestMethod]
    public async Task ClientSession_ListModelsAcceptsADeclaredProfile()
    {
        using var http = new HttpClient(new ModelsFailureHandler(
            HttpStatusCode.OK,
            """{"data":[{"id":"voice-profile","owned_by":"rodel-inference-profile"}]}"""));
        await using var session = ClientSession.Create(
            new Uri("http://127.0.0.1:11922/"),
            apiKey: null,
            http,
            ownsHttp: false);

        CollectionAssert.AreEqual(new[] { "voice-profile" }, (await session.ListModelsAsync()).ToArray());
    }

    private sealed class SpeechHandler : HttpMessageHandler
    {
        public string Body { get; private set; } = string.Empty;

        protected override async Task<HttpResponseMessage> SendAsync(
            HttpRequestMessage request,
            CancellationToken cancellationToken)
        {
            Body = await request.Content!.ReadAsStringAsync(cancellationToken);
            var response = new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new ByteArrayContent("RIFF\0\0\0\0WAVE"u8.ToArray()),
            };
            response.Content.Headers.ContentType = new System.Net.Http.Headers.MediaTypeHeaderValue("audio/wav");
            response.Headers.Add("X-Rodel-Audio-Duration-Ms", "2000");
            response.Headers.Add("X-Rodel-Generation-Duration-Ms", "1000");
            return response;
        }
    }

    private sealed class ModelsFailureHandler : HttpMessageHandler
    {
        private readonly HttpStatusCode _status;
        private readonly string _body;

        public ModelsFailureHandler(
            HttpStatusCode status,
            string body = """{"error":{"message":"catalog failed","type":"api_error"}}""")
        {
            _status = status;
            _body = body;
        }

        protected override Task<HttpResponseMessage> SendAsync(
            HttpRequestMessage request,
            CancellationToken cancellationToken) =>
            Task.FromResult(new HttpResponseMessage(_status)
            {
                Content = new StringContent(
                    _body,
                    Encoding.UTF8,
                    "application/json"),
            });
    }
}

#pragma warning restore MEAI001
