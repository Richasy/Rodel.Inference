// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Runtime.AudioCpp;
using Rodel.Inference.Server;

namespace Rodel.Inference.Tests;

[TestClass]
public sealed class OpenAiSpeechTests
{
    [TestMethod]
    public void ReadSpeechRequest_MapsVoiceReferenceAndSampling()
    {
        var (request, rejection) = ControlPlane.ReadSpeechRequest(new OpenAiSpeechRequestDto
        {
            Input = "Hello.",
            Voice = "Vivian",
            Language = "English",
            Instructions = "Warm.",
            ResponseFormat = "wav",
            Seed = 42,
            Temperature = 0.7F,
            VoiceReference = new OpenAiSpeechVoiceReferenceDto
            {
                Data = Convert.ToBase64String("RIFF"u8),
                MediaType = "audio/wav",
                Transcript = "Reference.",
            },
        });

        Assert.IsNull(rejection);
        Assert.IsNotNull(request);
        Assert.AreEqual("Vivian", request.Voice);
        Assert.AreEqual("Warm.", request.Instructions);
        Assert.AreEqual(42UL, request.Options!.Seed);
        Assert.AreEqual(0.7F, request.Options.Temperature);
        Assert.AreEqual("Reference.", request.VoiceReference!.Transcript);
        CollectionAssert.AreEqual("RIFF"u8.ToArray(), request.VoiceReference.Audio.ToArray());
    }

    [TestMethod]
    public void ReadSpeechRequest_RefusesUnsupportedOutputAndSpeed()
    {
        var output = ControlPlane.ReadSpeechRequest(new OpenAiSpeechRequestDto
        {
            Input = "Hello.",
            ResponseFormat = "mp3",
        });
        var speed = ControlPlane.ReadSpeechRequest(new OpenAiSpeechRequestDto
        {
            Input = "Hello.",
            Speed = 1.2F,
        });

        StringAssert.Contains(output.Rejection, "wav");
        StringAssert.Contains(speed.Rejection, "speed");
    }

    [TestMethod]
    public void ReadSpeechRequest_RefusesMalformedReferenceData()
    {
        var (request, rejection) = ControlPlane.ReadSpeechRequest(new OpenAiSpeechRequestDto
        {
            Input = "Hello.",
            VoiceReference = new OpenAiSpeechVoiceReferenceDto
            {
                Data = "not base64",
                MediaType = "audio/wav",
            },
        });

        Assert.IsNull(request);
        StringAssert.Contains(rejection, "base64");
    }

    [TestMethod]
    public void SpeechRequestPolicy_UsesTheModelsDeclaredTokenLimit()
    {
        var root = Path.Combine(Path.GetTempPath(), "rin-speech-policy-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        File.WriteAllText(
            Path.Combine(root, "config.json"),
            """{"model_type":"qwen3_tts","tts_model_type":"custom_voice"}""");
        File.WriteAllText(
            Path.Combine(root, "generation_config.json"),
            """{"max_new_tokens":8192}""");
        var artifacts = ModelArtifacts.AudioCppDirectory(root, "qwen3_tts");

        var accepted = AudioCppSpeechRequestPolicy.ValidateForModel(
            new SpeechSynthesisRequest("Hello.")
            {
                Voice = "Vivian",
                Options = new SpeechSynthesisOptions { MaxTokens = 8192 },
            },
            artifacts);
        var refused = AudioCppSpeechRequestPolicy.ValidateForModel(
            new SpeechSynthesisRequest("Hello.")
            {
                Voice = "Vivian",
                Options = new SpeechSynthesisOptions { MaxTokens = 8193 },
            },
            artifacts);

        Assert.IsNull(accepted);
        StringAssert.Contains(refused, "8192");
        Directory.Delete(root, recursive: true);
    }
}
