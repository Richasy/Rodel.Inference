// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Microsoft.Extensions.AI;

using Rodel.Inference.Server;

namespace Rodel.Inference.Tests;

#pragma warning disable MEAI001

[TestClass]
public sealed class SpeakCommandTests
{
    [TestMethod]
    public void Validate_RefusesConflictingVoiceModesAndInvalidSampling()
    {
        var conflict = Options() with
        {
            Voice = "Vivian",
            ReferenceAudio = "voice.wav",
        };
        var orphanedTranscript = Options() with
        {
            ReferenceAudio = string.Empty,
            ReferenceText = "Reference.",
        };
        var topP = Options() with { TopP = 1.1F };
        var notANumber = Options() with { TopP = float.NaN };
        var infinity = Options() with { RepetitionPenalty = float.PositiveInfinity };
        var zeroTemperature = Options() with { Temperature = 0 };
        var oversizedSeed = Options() with { Seed = (ulong)uint.MaxValue + 1 };

        StringAssert.Contains(SpeakCommand.Validate(conflict), "cannot be combined");
        StringAssert.Contains(SpeakCommand.Validate(orphanedTranscript), "requires --reference-audio");
        StringAssert.Contains(SpeakCommand.Validate(topP), "between 0 and 1");
        StringAssert.Contains(SpeakCommand.Validate(notANumber), "finite");
        StringAssert.Contains(SpeakCommand.Validate(infinity), "finite");
        StringAssert.Contains(SpeakCommand.Validate(zeroTemperature), "positive");
        StringAssert.Contains(SpeakCommand.Validate(oversizedSeed), "4294967295");
        Assert.IsNull(SpeakCommand.Validate(Options() with { TopK = 0, Seed = uint.MaxValue }));
    }

    [TestMethod]
    public void BuildRequestOptions_MapsVoiceReferenceAndSampling()
    {
        var options = SpeakCommand.BuildRequestOptions(
            Options() with
            {
                Language = "English",
                Instructions = "Warm.",
                ReferenceText = "Reference.",
                Seed = 42,
                Temperature = 0.7F,
                TopK = 35,
            },
            "RIFF\0\0\0\0WAVE"u8.ToArray());

        Assert.AreEqual("English", options.Language);
        Assert.AreEqual("wav", options.AudioFormat);
        Assert.AreEqual("Warm.", options.AdditionalProperties!["instructions"]);
        Assert.AreEqual("Reference.", options.AdditionalProperties["reference_text"]);
        Assert.AreEqual(42UL, options.AdditionalProperties["seed"]);
        Assert.AreEqual(0.7F, options.AdditionalProperties["temperature"]);
        Assert.AreEqual(35, options.AdditionalProperties["top_k"]);
        var reference = (DataContent)options.AdditionalProperties["voice_reference"]!;
        Assert.AreEqual("audio/wav", reference.MediaType);
    }

    [TestMethod]
    public async Task WriteAtomicallyAsync_ReplacesTheCompletedFileAndLeavesNoPartial()
    {
        var root = Path.Combine(Path.GetTempPath(), "rin-speak-" + Guid.NewGuid().ToString("N"));
        var output = Path.Combine(root, "speech.wav");
        Directory.CreateDirectory(root);
        await File.WriteAllTextAsync(output, "old");

        await SpeakCommand.WriteAtomicallyAsync(
            output,
            "RIFF"u8.ToArray(),
            protectedPath: null,
            CancellationToken.None);

        CollectionAssert.AreEqual("RIFF"u8.ToArray(), await File.ReadAllBytesAsync(output));
        Assert.IsFalse(Directory.EnumerateFiles(root, "*.partial-*").Any());
        Directory.Delete(root, recursive: true);
    }

    [TestMethod]
    public async Task WriteAtomicallyAsync_CancellationPreservesThePreviousFile()
    {
        var root = Path.Combine(Path.GetTempPath(), "rin-speak-" + Guid.NewGuid().ToString("N"));
        var output = Path.Combine(root, "speech.wav");
        Directory.CreateDirectory(root);
        await File.WriteAllTextAsync(output, "old");
        using var cancellation = new CancellationTokenSource();
        cancellation.Cancel();

        await Assert.ThrowsAsync<OperationCanceledException>(
            () => SpeakCommand
                .WriteAtomicallyAsync(
                    output,
                    "RIFF"u8.ToArray(),
                    protectedPath: null,
                    cancellation.Token)
                .AsTask());

        Assert.AreEqual("old", await File.ReadAllTextAsync(output));
        Assert.IsFalse(Directory.EnumerateFiles(root, "*.partial-*").Any());
        Directory.Delete(root, recursive: true);
    }

    [TestMethod]
    public void PathsConflict_NormalizesEquivalentPaths()
    {
        var root = Path.Combine(Path.GetTempPath(), "rin-speak-path");

        Assert.IsTrue(SpeakCommand.PathsConflict(
            Path.Combine(root, "voice.wav"),
            Path.Combine(root, ".", "voice.wav")));
    }

    [TestMethod]
    public async Task WriteAtomicallyAsync_RefusesAProtectedReferenceAlias()
    {
        var root = Path.Combine(Path.GetTempPath(), "rin-speak-" + Guid.NewGuid().ToString("N"));
        var reference = Path.Combine(root, "voice.wav");
        Directory.CreateDirectory(root);
        await File.WriteAllTextAsync(reference, "reference");

        await Assert.ThrowsExactlyAsync<IOException>(
            () => SpeakCommand
                .WriteAtomicallyAsync(
                    Path.Combine(root, ".", "voice.wav"),
                    "RIFF"u8.ToArray(),
                    reference,
                    CancellationToken.None)
                .AsTask());

        Assert.AreEqual("reference", await File.ReadAllTextAsync(reference));
        Assert.IsFalse(Directory.EnumerateFiles(root, "*.partial-*").Any());
        Directory.Delete(root, recursive: true);
    }

    [TestMethod]
    public void PathsConflict_RecognizesAWindowsExtendedPath()
    {
        if (!OperatingSystem.IsWindows())
        {
            return;
        }

        var root = Path.Combine(Path.GetTempPath(), "rin-speak-" + Guid.NewGuid().ToString("N"));
        var reference = Path.Combine(root, "voice.wav");
        Directory.CreateDirectory(root);
        File.WriteAllText(reference, "reference");

        Assert.IsTrue(SpeakCommand.PathsConflict(reference, @"\\?\" + reference));

        Directory.Delete(root, recursive: true);
    }

    [TestMethod]
    public void AtomicWaveOutput_RefusesAnExistingDirectoryBeforeWriting()
    {
        var root = Path.Combine(Path.GetTempPath(), "rin-speak-" + Guid.NewGuid().ToString("N"));
        var output = Path.Combine(root, "result.wav");
        Directory.CreateDirectory(output);

        var failure = Assert.ThrowsExactly<IOException>(() => AtomicWaveOutput.Reserve(output, protectedPath: null));

        StringAssert.Contains(failure.Message, "directory");
        Assert.IsFalse(Directory.EnumerateFiles(root, "*.partial-*").Any());
        Directory.Delete(root, recursive: true);
    }

    [TestMethod]
    public void DescribeMetrics_UsesTheWorkerMeasurements()
    {
        var response = new TextToSpeechResponse
        {
            AdditionalProperties = new AdditionalPropertiesDictionary
            {
                ["audio_duration_ms"] = 2400D,
                ["generation_duration_ms"] = 932D,
                ["real_time_factor"] = 0.388D,
            },
        };

        Assert.AreEqual(
            "audio 2.40s · generated in 0.93s · RTF 0.388",
            SpeakCommand.DescribeMetrics(response));
    }

    private static SpeakCommandOptions Options() => new()
    {
        Model = "hf:Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        Text = "Hello.",
        Output = "speech.wav",
    };
}

#pragma warning restore MEAI001
