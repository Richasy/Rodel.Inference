using System.Net;
using System.Text;

using Microsoft.Extensions.AI;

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
}

#pragma warning restore MEAI001
