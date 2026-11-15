// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Microsoft.Extensions.AI;
using Microsoft.Win32.SafeHandles;
using Rodel.Inference.Core;
using Rodel.Inference.Runtime.AudioCpp;
using System.ComponentModel;
using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;

namespace Rodel.Inference.Server;

#pragma warning disable MEAI001

internal sealed record SpeakCommandOptions
{
    public required string Model { get; init; }

    public required string Text { get; init; }

    public string? Voice { get; init; }

    public string? Language { get; init; }

    public string? Instructions { get; init; }

    public string? ReferenceAudio { get; init; }

    public string? ReferenceText { get; init; }

    public required string Output { get; init; }

    public bool Local { get; init; }

    public bool Play { get; init; }

    public bool AcceptLicense { get; init; }

    public ulong? Seed { get; init; }

    public float? Temperature { get; init; }

    public float? TopP { get; init; }

    public int? TopK { get; init; }

    public int? MaxTokens { get; init; }

    public float? RepetitionPenalty { get; init; }
}

internal static partial class SpeakCommand
{
    internal static async Task<int> ExecuteAsync(
        SpeakCommandOptions options,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(options);
        var reporter = new ConsoleReporter(Console.Out, !Console.IsOutputRedirected);

        if (!ModelReference.TryParse(options.Model, out var reference))
        {
            reporter.Failure($"'{options.Model}' is not a valid model reference.");
            return 2;
        }

        if (Validate(options) is { } invalid)
        {
            reporter.Failure(invalid);
            return 2;
        }

        string outputPath;
        string? referencePath;
        try
        {
            outputPath = Path.GetFullPath(options.Output);
            referencePath = options.ReferenceAudio is { Length: > 0 }
                ? Path.GetFullPath(options.ReferenceAudio)
                : null;
            if (referencePath is not null && PathsConflict(outputPath, referencePath))
            {
                reporter.Failure("The output path cannot overwrite the reference audio.");
                return 2;
            }
        }
        catch (Exception failure) when (failure is ArgumentException
            or NotSupportedException
            or PathTooLongException
            or IOException
            or UnauthorizedAccessException)
        {
            reporter.Failure($"Invalid audio path: {failure.Message}");
            return 2;
        }

        ReadOnlyMemory<byte> referenceAudio = default;
        if (referencePath is not null)
        {
            if (!File.Exists(referencePath))
            {
                reporter.Failure($"Reference audio was not found: {referencePath}");
                return 1;
            }

            try
            {
                referenceAudio = await File.ReadAllBytesAsync(referencePath, cancellationToken).ConfigureAwait(false);
            }
            catch (Exception failure) when (failure is IOException or UnauthorizedAccessException)
            {
                reporter.Failure($"Reference audio could not be read: {failure.Message}");
                return 1;
            }

            if (!IsWave(referenceAudio.Span))
            {
                reporter.Failure("Reference audio must be a WAV file.");
                return 2;
            }
        }

        if (!reference.IsQualified)
        {
            using var context = await CommandContext
                .CreateAsync(cancellationToken: cancellationToken)
                .ConfigureAwait(false);
            var state = await context.Index.GetAsync(cancellationToken: cancellationToken).ConfigureAwait(false);
            reporter.Refusal(ShortNameRefusal.Compose(reference, state, "pull"));
            return 1;
        }

        using var output = TryReserveOutput(outputPath, referencePath, reporter);
        if (output is null)
        {
            return 1;
        }

        InferenceEngine? engine = null;
        try
        {
            engine = await InferenceEngine
                .CreateAsync(
                    options.Local
                        ? new InferenceEngineOptions { Mode = InferenceMode.Embedded }
                        : null,
                    cancellationToken)
                .ConfigureAwait(false);

            if (engine.Mode is InferenceMode.Embedded)
            {
                var artifacts = await PrepareLocalModelAsync(
                        reference,
                        options.AcceptLicense,
                        reporter,
                        cancellationToken)
                    .ConfigureAwait(false);
                if (artifacts is null)
                {
                    return 1;
                }

                if (AudioCppSpeechRequestPolicy.ValidateForModel(
                    ToCanonicalRequest(options, referenceAudio),
                    artifacts) is { } rejection)
                {
                    reporter.Failure(rejection);
                    return 2;
                }
            }

            ITextToSpeechClient speech;
            try
            {
                speech = await engine
                    .GetTextToSpeechClientAsync(reference.ToString(), cancellationToken)
                    .ConfigureAwait(false);
            }
            catch (ModelLoadException failure) when (
                engine.Mode is InferenceMode.Client
                && engine.Resolution.Endpoint?.IsExplicit != true
                && failure.Error.Kind is InferenceErrorKind.ModelNotFound)
            {
                reporter.Detail("the running service does not provide this model; using a private worker");
                await engine.DisposeAsync().ConfigureAwait(false);
                engine = null;
                var artifacts = await PrepareLocalModelAsync(
                        reference,
                        options.AcceptLicense,
                        reporter,
                        cancellationToken)
                    .ConfigureAwait(false);
                if (artifacts is null)
                {
                    return 1;
                }

                if (AudioCppSpeechRequestPolicy.ValidateForModel(
                    ToCanonicalRequest(options, referenceAudio),
                    artifacts) is { } rejection)
                {
                    reporter.Failure(rejection);
                    return 2;
                }

                engine = await InferenceEngine
                    .CreateAsync(
                        new InferenceEngineOptions { Mode = InferenceMode.Embedded },
                        cancellationToken)
                    .ConfigureAwait(false);
                speech = await engine
                    .GetTextToSpeechClientAsync(reference.ToString(), cancellationToken)
                    .ConfigureAwait(false);
            }

            reporter.Detail(engine.Resolution.Explanation);

            using (speech)
            {
                using var spinner = new ConsoleSpinner(
                    Console.IsOutputRedirected ? null : Console.Out,
                    "synthesizing",
                    reporter.Console.Profile.Capabilities.Unicode,
                    reporter.Console.Profile.Capabilities.Ansi);

                TextToSpeechResponse response;
                spinner.Start();
                try
                {
                    response = await speech
                        .GetAudioAsync(
                            options.Text,
                            BuildRequestOptions(options, referenceAudio),
                            cancellationToken)
                        .ConfigureAwait(false);
                }
                finally
                {
                    spinner.Stop();
                }

                var audio = response.Contents
                    .OfType<DataContent>()
                    .FirstOrDefault(content =>
                        string.Equals(content.MediaType, "audio/wav", StringComparison.OrdinalIgnoreCase));
                if (audio is null || !IsWave(audio.Data.Span))
                {
                    reporter.Failure("The speech backend returned no valid WAV audio.");
                    return 1;
                }

                try
                {
                    await output.PublishAsync(audio.Data, cancellationToken).ConfigureAwait(false);
                }
                catch (Exception failure) when (failure is IOException or UnauthorizedAccessException)
                {
                    reporter.Failure($"Could not write '{outputPath}': {failure.Message}");
                    return 1;
                }

                reporter.Blank();
                reporter.Section("Speech");
                reporter.Success("WAV saved");
                reporter.Path(outputPath);
                if (DescribeMetrics(response) is { } metrics)
                {
                    reporter.Detail(metrics);
                }
            }

            if (options.Play)
            {
                TryPlay(outputPath, reporter);
            }

            return 0;
        }
        catch (ModelLoadException failure)
        {
            reporter.Failure(failure.Message);
            if (failure.Error.Detail is { Length: > 0 } detail)
            {
                reporter.Detail(detail);
            }

            return failure.Error.Kind is InferenceErrorKind.InvalidRequest ? 2 : 1;
        }
        catch (Exception failure) when (failure is InvalidOperationException
            or NotSupportedException
            or ArgumentException
            or InvalidDataException
            or IOException
            or HttpRequestException
            or TimeoutException)
        {
            reporter.Failure(failure.Message);
            return 1;
        }
        finally
        {
            if (engine is not null)
            {
                await engine.DisposeAsync().ConfigureAwait(false);
            }
        }
    }

    internal static string? Validate(SpeakCommandOptions options)
    {
        if (string.IsNullOrWhiteSpace(options.Text))
        {
            return "Text must not be empty.";
        }

        if (string.IsNullOrWhiteSpace(options.Output)
            || !string.Equals(Path.GetExtension(options.Output), ".wav", StringComparison.OrdinalIgnoreCase))
        {
            return "--output must name a .wav file.";
        }

        if (!string.IsNullOrWhiteSpace(options.ReferenceText)
            && string.IsNullOrWhiteSpace(options.ReferenceAudio))
        {
            return "--reference-text requires --reference-audio.";
        }

        if (options.Voice is { Length: > 0 } && options.ReferenceAudio is { Length: > 0 })
        {
            return "--voice and --reference-audio describe different voice modes and cannot be combined.";
        }

        return AudioCppSpeechRequestPolicy.ValidateCommon(ToCanonicalOptions(options))?.Replace('_', '-');
    }

    internal static async ValueTask WriteAtomicallyAsync(
        string outputPath,
        ReadOnlyMemory<byte> audio,
        string? protectedPath,
        CancellationToken cancellationToken)
    {
        using var output = AtomicWaveOutput.Reserve(outputPath, protectedPath);
        await output.PublishAsync(audio, cancellationToken).ConfigureAwait(false);
    }

    internal static bool PathsConflict(string first, string second)
    {
        if (OperatingSystem.IsWindows() && File.Exists(first) && File.Exists(second))
        {
            return WindowsFileId.Read(first) == WindowsFileId.Read(second);
        }

        var comparison = OperatingSystem.IsWindows() || OperatingSystem.IsMacOS()
            ? StringComparison.OrdinalIgnoreCase
            : StringComparison.Ordinal;
        return string.Equals(ResolveLinks(first), ResolveLinks(second), comparison);
    }

    internal static TextToSpeechOptions BuildRequestOptions(
        SpeakCommandOptions options,
        ReadOnlyMemory<byte> referenceAudio)
    {
        var additional = new AdditionalPropertiesDictionary();
        Add(additional, "instructions", options.Instructions);
        Add(additional, "reference_text", options.ReferenceText);
        Add(additional, "seed", options.Seed);
        Add(additional, "temperature", options.Temperature);
        Add(additional, "top_p", options.TopP);
        Add(additional, "top_k", options.TopK);
        Add(additional, "max_tokens", options.MaxTokens);
        Add(additional, "repetition_penalty", options.RepetitionPenalty);

        if (!referenceAudio.IsEmpty)
        {
            additional["voice_reference"] = new DataContent(referenceAudio, "audio/wav");
        }

        return new TextToSpeechOptions
        {
            VoiceId = options.Voice,
            Language = options.Language,
            AudioFormat = "wav",
            AdditionalProperties = additional,
        };
    }

    private static SpeechSynthesisOptions ToCanonicalOptions(SpeakCommandOptions options) =>
        new()
        {
            Seed = options.Seed,
            Temperature = options.Temperature,
            TopP = options.TopP,
            TopK = options.TopK,
            MaxTokens = options.MaxTokens,
            RepetitionPenalty = options.RepetitionPenalty,
        };

    private static SpeechSynthesisRequest ToCanonicalRequest(
        SpeakCommandOptions options,
        ReadOnlyMemory<byte> referenceAudio) =>
        new(options.Text)
        {
            Voice = options.Voice,
            Language = options.Language,
            Instructions = options.Instructions,
            VoiceReference = referenceAudio.IsEmpty
                ? null
                : new SpeechVoiceReference(referenceAudio, "audio/wav", options.ReferenceText),
            Options = ToCanonicalOptions(options),
        };

    private static void Add<T>(AdditionalPropertiesDictionary target, string key, T? value)
        where T : struct
    {
        if (value is { } present)
        {
            target[key] = present;
        }
    }

    private static void Add(AdditionalPropertiesDictionary target, string key, string? value)
    {
        if (value is { Length: > 0 })
        {
            target[key] = value;
        }
    }

    internal static string? DescribeMetrics(TextToSpeechResponse response)
    {
        var additional = response.AdditionalProperties;
        var audioMs = ReadDouble(additional, "audio_duration_ms");
        var generationMs = ReadDouble(additional, "generation_duration_ms");
        var rtf = ReadDouble(additional, "real_time_factor");

        if (audioMs is null && generationMs is null && rtf is null)
        {
            return null;
        }

        var parts = new List<string>(3);
        if (audioMs is { } audio)
        {
            parts.Add($"audio {audio / 1000:F2}s");
        }

        if (generationMs is { } generation)
        {
            parts.Add($"generated in {generation / 1000:F2}s");
        }

        if (rtf is { } realTimeFactor)
        {
            parts.Add($"RTF {realTimeFactor:F3}");
        }

        return string.Join(" · ", parts);
    }

    private static double? ReadDouble(AdditionalPropertiesDictionary? properties, string key)
    {
        if (properties is null || !properties.TryGetValue(key, out var value))
        {
            return null;
        }

        return value is double number && double.IsFinite(number) ? number : null;
    }

    private static bool IsWave(ReadOnlySpan<byte> data) =>
        data.Length >= 12
        && data[..4].SequenceEqual("RIFF"u8)
        && data.Slice(8, 4).SequenceEqual("WAVE"u8);

    private static async Task<ModelArtifacts?> PrepareLocalModelAsync(
        ModelReference reference,
        bool acceptLicense,
        ConsoleReporter reporter,
        CancellationToken cancellationToken)
    {
        using var context = await CommandContext
            .CreateAsync(
                payloadProgress: reporter.PayloadProgress(),
                cancellationToken: cancellationToken)
            .ConfigureAwait(false);

        if (StorePaths.CheckWritable(context.Paths.Models.Path) is { } problem)
        {
            reporter.Failure($"models directory is not usable: {problem}");
            reporter.Detail("change it with: rin config set --models-dir <path>");
            return null;
        }

        if (StorePaths.CheckNativeSafety(context.Paths.Models.Path) is { } risk)
        {
            reporter.Warning($"models path {risk}");
        }

        reporter.Blank();
        var acquired = await ModelAcquisition
            .AcquireAsync(
                context,
                reporter,
                reference,
                "speak",
                acceptLicense,
                cancellationToken)
            .ConfigureAwait(false);
        if (acquired is null)
        {
            return null;
        }

        if (acquired.Manifest.IsAudioCppDirectory)
        {
            return ModelAcquisition.Artifacts(context, acquired.Manifest);
        }

        reporter.Failure($"'{reference}' is not a supported speech-synthesis model.");
        return null;
    }

    private static AtomicWaveOutput? TryReserveOutput(
        string outputPath,
        string? protectedPath,
        ConsoleReporter reporter)
    {
        try
        {
            return AtomicWaveOutput.Reserve(outputPath, protectedPath);
        }
        catch (Exception failure) when (failure is ArgumentException
            or NotSupportedException
            or PathTooLongException
            or IOException
            or UnauthorizedAccessException)
        {
            reporter.Failure($"Could not prepare '{outputPath}': {failure.Message}");
            return null;
        }
    }

    private static string ResolveLinks(string path)
    {
        var fullPath = Path.GetFullPath(path);
        var root = Path.GetPathRoot(fullPath)!;
        var current = root;

        foreach (var segment in fullPath[root.Length..].Split(
            Path.DirectorySeparatorChar,
            StringSplitOptions.RemoveEmptyEntries))
        {
            var candidate = Path.Combine(current, segment);
            FileSystemInfo? entry = Directory.Exists(candidate)
                ? new DirectoryInfo(candidate)
                : File.Exists(candidate)
                    ? new FileInfo(candidate)
                    : null;
            current = entry?.ResolveLinkTarget(returnFinalTarget: true)?.FullName ?? candidate;
        }

        return Path.GetFullPath(current);
    }

    private static void TryPlay(string path, ConsoleReporter reporter)
    {
        try
        {
            using var process = Process.Start(new ProcessStartInfo(path) { UseShellExecute = true });
        }
        catch (Exception failure) when (failure is Win32Exception or InvalidOperationException)
        {
            reporter.Warning($"WAV was saved, but the default player could not be opened: {failure.Message}");
        }
    }

    private readonly record struct WindowsFileId(uint Volume, uint High, uint Low)
    {
        public static unsafe WindowsFileId Read(string path)
        {
            using var handle = File.OpenHandle(
                path,
                FileMode.Open,
                FileAccess.Read,
                FileShare.ReadWrite | FileShare.Delete);
            ByHandleFileInformation information;
            if (!GetFileInformationByHandle(handle, &information))
            {
                throw new IOException(
                    $"Could not identify '{path}'.",
                    new Win32Exception(Marshal.GetLastPInvokeError()));
            }

            return new WindowsFileId(
                information.VolumeSerialNumber,
                information.FileIndexHigh,
                information.FileIndexLow);
        }
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct ByHandleFileInformation
    {
        public uint FileAttributes;
        public FileTime CreationTime;
        public FileTime LastAccessTime;
        public FileTime LastWriteTime;
        public uint VolumeSerialNumber;
        public uint FileSizeHigh;
        public uint FileSizeLow;
        public uint NumberOfLinks;
        public uint FileIndexHigh;
        public uint FileIndexLow;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct FileTime
    {
        public uint Low;
        public uint High;
    }

    [LibraryImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static unsafe partial bool GetFileInformationByHandle(
        SafeFileHandle file,
        ByHandleFileInformation* information);
}

internal sealed class AtomicWaveOutput : IDisposable
{
    private readonly string? _protectedPath;
    private FileStream? _stream;
    private bool _published;

    private AtomicWaveOutput(
        string fullPath,
        string temporaryPath,
        string? protectedPath,
        FileStream stream)
    {
        FullPath = fullPath;
        TemporaryPath = temporaryPath;
        _protectedPath = protectedPath;
        _stream = stream;
    }

    public string FullPath { get; }

    internal string TemporaryPath { get; }

    public static AtomicWaveOutput Reserve(string outputPath, string? protectedPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(outputPath);
        var fullPath = Path.GetFullPath(outputPath);
        if (Directory.Exists(fullPath))
        {
            throw new IOException($"'{fullPath}' is a directory, not a WAV file.");
        }

        if (protectedPath is not null && SpeakCommand.PathsConflict(fullPath, protectedPath))
        {
            throw new IOException("The output path resolves to the reference audio.");
        }

        Directory.CreateDirectory(Path.GetDirectoryName(fullPath)!);
        var temporary = fullPath + ".partial-" + Guid.NewGuid().ToString("N");
        var stream = new FileStream(
            temporary,
            new FileStreamOptions
            {
                Mode = FileMode.CreateNew,
                Access = FileAccess.Write,
                Share = FileShare.Read,
                Options = FileOptions.Asynchronous,
            });
        return new AtomicWaveOutput(fullPath, temporary, protectedPath, stream);
    }

    public async ValueTask PublishAsync(
        ReadOnlyMemory<byte> audio,
        CancellationToken cancellationToken)
    {
        ObjectDisposedException.ThrowIf(_stream is null, this);
        await _stream.WriteAsync(audio, cancellationToken).ConfigureAwait(false);
        await _stream.FlushAsync(cancellationToken).ConfigureAwait(false);
        _stream.Dispose();
        _stream = null;

        if (_protectedPath is not null && SpeakCommand.PathsConflict(FullPath, _protectedPath))
        {
            throw new IOException("The output path resolves to the reference audio.");
        }

        File.Move(TemporaryPath, FullPath, overwrite: true);
        _published = true;
    }

    public void Dispose()
    {
        _stream?.Dispose();
        _stream = null;
        if (_published)
        {
            return;
        }

        try
        {
            if (File.Exists(TemporaryPath))
            {
                File.Delete(TemporaryPath);
            }
        }
        catch (Exception failure) when (failure is IOException or UnauthorizedAccessException)
        {
        }
    }
}

#pragma warning restore MEAI001
