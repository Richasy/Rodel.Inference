// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Microsoft.ML.OnnxRuntimeGenAI;
using System.Diagnostics;
using System.Globalization;
using System.Text;

namespace Rodel.Inference.Runtime.Onnx;

/// <summary>
/// The worker side of the ONNX Runtime GenAI backend: loads one model and serves it over stdio.
/// </summary>
/// <remarks>
/// <para>
/// <b>This is the process that loads the native library, and it is the only one allowed to.</b> It
/// is launched as a child, loads exactly one model once, reports ready or a startup failure, then
/// serves sequential inference requests until it is told to shut down or its input ends. If the
/// runtime faults — an access violation, a native assertion — only this child dies, which is the
/// whole reason it exists (ADR 0001 D2; onnxruntime-genai #1830).
/// </para>
/// <para>
/// <b>Single-flight.</b> One model, one request at a time. The parent serialises calls, and the
/// worker still runs generation on its own task so the reader stays free to receive a
/// <see cref="OnnxGenAiFrames.Cancel"/> and act on the active generator.
/// </para>
/// <para>
/// <b>Unload is process exit.</b> There is no partial teardown here: <c>Dispose()</c> on a GenAI
/// model leaves device memory behind and the next load grows (onnxruntime-genai #1773), so the
/// scheduler unloads by killing the process, and this host simply exits when its input closes.
/// </para>
/// </remarks>
public static class OnnxGenAiWorkerHost
{
    /// <summary>The switch that turns the executable into this worker.</summary>
    public const string WorkerArgument = "--onnx-genai-worker";

    /// <summary>The switch that runs the worker as a hardware probe rather than a model server.</summary>
    public const string ProbeArgument = "--probe";

    private const string NativeArgument = "--native";
    private const string ModelArgument = "--model";
    private const string ProviderArgument = "--provider";
    private const string DeviceArgument = "--device";
    private const string ContextArgument = "--ctx";

    /// <summary>
    /// Runs the worker: parses its launch arguments, loads the model, and serves requests.
    /// </summary>
    /// <param name="args">The process arguments, starting with <see cref="WorkerArgument"/>.</param>
    /// <returns>The process exit code: 0 on a clean shutdown, non-zero when the model never loaded.</returns>
    public static int Run(string[] args)
    {
        ArgumentNullException.ThrowIfNull(args);

        // Both halves of the stdio protocol are UTF-8 without a preamble. Leaving stdin on the
        // Windows console code page preserves JSON punctuation while silently corrupting raw CJK
        // message content before it reaches the tokenizer.
        Console.InputEncoding = OnnxGenAiProcessLauncher.ProtocolEncoding;
        Console.OutputEncoding = OnnxGenAiProcessLauncher.ProtocolEncoding;

        OnnxGenAiWorkerArguments parsed;
        try
        {
            parsed = OnnxGenAiWorkerArguments.Parse(args);
        }
        catch (Exception failure) when (failure is ArgumentException or FormatException or OverflowException)
        {
            WriteLine(Console.Out, OnnxGenAiProtocol.WriteResponse(Startup(
                InferenceErrorKind.InvalidRequest,
                "The ONNX Runtime GenAI worker was launched with invalid arguments.",
                failure.Message)));
            return 2;
        }

        foreach (var directory in parsed.NativeDirectories)
        {
            try
            {
                OnnxNativeLoader.AddSearchDirectory(directory);
            }
            catch (DirectoryNotFoundException failure)
            {
                WriteLine(Console.Out, OnnxGenAiProtocol.WriteResponse(Startup(
                    InferenceErrorKind.ModelLoadFailed,
                    "A native payload directory could not be added to the loader search path.",
                    failure.Message)));
                return 3;
            }
        }

        return parsed.Probe ? RunProbe(parsed) : RunServe(parsed);
    }

    private static int RunProbe(OnnxGenAiWorkerArguments parsed)
    {
        // A behavioural check that this payload can actually run models on this machine - the CUDA 13
        // versus 12 decision the proof measured - plus a whole-device NVML read and the runtime's IR
        // ceiling. It loads no model, but it does touch native on every path:
        //
        //  - an accelerated tuple brings its provider up (which loads the provider library and its
        //    dependencies, exactly what fails when the archive's CUDA toolkit does not match);
        //  - the generation library's own native binary is loaded and called, so a tuple with a
        //    missing or incompatible onnxruntime-genai.dll is rejected here rather than seconds into
        //    a real load - the CPU tuple included, whose model config may still require CUDA and will
        //    then fail at Serve, which is correct;
        //  - the plain CPU ONNX Runtime path is loaded to measure the IR ceiling, so a model
        //    declaring a newer IR can be refused before a worker is launched.
        if (parsed.ProviderKey is { Length: > 0 } provider)
        {
            if (OnnxGenAiEpProbe.TryLoadProvider(provider, parsed.DeviceId) is { } providerFailure)
            {
                return Fail(
                    $"The '{provider}' execution provider could not be loaded from this payload.",
                    providerFailure);
            }
        }

        if (OnnxGenAiEpProbe.TryLoadGenAi() is { } genAiFailure)
        {
            return Fail(
                "The ONNX Runtime GenAI generation library could not be loaded from this payload.",
                genAiFailure);
        }

        int? ceiling;
        try
        {
            ceiling = OnnxDeviceEnumerator.MeasureIrCeiling();
        }
        catch (Exception failure) when (failure is DllNotFoundException
            or BadImageFormatException
            or EntryPointNotFoundException)
        {
            return Fail(
                "The ONNX Runtime native library could not be loaded from this payload.",
                failure.Message.ReplaceLineEndings(" "));
        }

        var memory = parsed.ProviderKey is not null ? NvmlMemory.TryRead((uint)parsed.DeviceId) : null;

        WriteLine(Console.Out, OnnxGenAiProtocol.WriteResponse(new OnnxGenAiResponseFrame
        {
            ProtocolVersion = OnnxGenAiFrames.ProtocolVersion,
            Type = OnnxGenAiFrames.Ready,
            DeviceTotalBytes = memory?.TotalBytes,
            DeviceFreeBytes = memory?.FreeBytes,
            MaxIrVersion = ceiling,
        }));

        return 0;

        static int Fail(string message, string detail)
        {
            WriteLine(Console.Out, OnnxGenAiProtocol.WriteResponse(Startup(
                InferenceErrorKind.ModelLoadFailed,
                message,
                detail)));
            return 4;
        }
    }

    private static int RunServe(OnnxGenAiWorkerArguments parsed)
    {
        var beforeLoad = parsed.ProviderKey is not null ? NvmlMemory.TryRead((uint)parsed.DeviceId) : null;

        Model model;
        Tokenizer tokenizer;
        try
        {
            (model, tokenizer) = Load(parsed);
        }
        catch (OnnxRuntimeGenAIException failure)
        {
            WriteLine(Console.Out, OnnxGenAiProtocol.WriteResponse(Startup(
                InferenceErrorKind.ModelLoadFailed,
                $"The ONNX Runtime GenAI model at '{parsed.ModelDirectory}' failed to load.",
                failure.Message.ReplaceLineEndings(" "))));
            return 4;
        }
        catch (Exception failure) when (failure is DllNotFoundException
            or BadImageFormatException
            or InvalidOperationException)
        {
            WriteLine(Console.Out, OnnxGenAiProtocol.WriteResponse(Startup(
                InferenceErrorKind.ModelLoadFailed,
                $"The ONNX Runtime GenAI model at '{parsed.ModelDirectory}' failed to load.",
                $"{failure.GetType().Name}: {failure.Message.ReplaceLineEndings(" ")}")));
            return 4;
        }

        using (model)
        using (tokenizer)
        {
            var afterLoad = parsed.ProviderKey is not null ? NvmlMemory.TryRead((uint)parsed.DeviceId) : null;
            var (deviceMemory, known) = MeasureLoad(beforeLoad, afterLoad);

            WriteLine(Console.Out, OnnxGenAiProtocol.WriteResponse(new OnnxGenAiResponseFrame
            {
                ProtocolVersion = OnnxGenAiFrames.ProtocolVersion,
                Type = OnnxGenAiFrames.Ready,
                DeviceMemory = deviceMemory,
                DeviceMemoryKnown = known,
            }));

            return new OnnxGenAiWorkerSession(model, tokenizer).Serve();
        }
    }

    /// <summary>
    /// Builds the argument list a launcher appends after its own prefix, to serve a model.
    /// </summary>
    /// <param name="payload">The installed payload whose native directories the worker loads.</param>
    /// <param name="dependencyDirectories">
    /// Trusted CUDA toolkit directories the payload's provider depends on, added to the loader search
    /// path alongside the payload's own; empty for a tuple that needs none.
    /// </param>
    /// <param name="modelDirectory">The model directory to load.</param>
    /// <param name="contextLength">The context length, or null to use the model's own.</param>
    /// <returns>The worker's own arguments, without the launcher prefix.</returns>
    public static IReadOnlyList<string> BuildArguments(
        OnnxGenAiPayload payload,
        IReadOnlyList<string> dependencyDirectories,
        string modelDirectory,
        int? contextLength)
    {
        ArgumentNullException.ThrowIfNull(payload);
        ArgumentNullException.ThrowIfNull(dependencyDirectories);
        ArgumentException.ThrowIfNullOrWhiteSpace(modelDirectory);

        var arguments = new List<string> { WorkerArgument };
        AppendNatives(arguments, payload, dependencyDirectories);

        arguments.Add(ModelArgument);
        arguments.Add(modelDirectory);

        AppendProvider(arguments, payload);

        if (contextLength is > 0)
        {
            arguments.Add(ContextArgument);
            arguments.Add(contextLength.Value.ToString(CultureInfo.InvariantCulture));
        }

        return arguments;
    }

    /// <summary>
    /// Builds the argument list to probe whether a payload's execution provider loads here.
    /// </summary>
    /// <param name="payload">The installed payload to probe.</param>
    /// <param name="dependencyDirectories">
    /// Trusted CUDA toolkit directories the payload's provider depends on, added to the loader search
    /// path alongside the payload's own; empty for a tuple that needs none.
    /// </param>
    /// <returns>The worker's own arguments, without the launcher prefix.</returns>
    public static IReadOnlyList<string> BuildProbeArguments(
        OnnxGenAiPayload payload,
        IReadOnlyList<string> dependencyDirectories)
    {
        ArgumentNullException.ThrowIfNull(payload);
        ArgumentNullException.ThrowIfNull(dependencyDirectories);

        var arguments = new List<string> { WorkerArgument, ProbeArgument };
        AppendNatives(arguments, payload, dependencyDirectories);
        AppendProvider(arguments, payload);
        return arguments;
    }

    private static void AppendNatives(
        List<string> arguments,
        OnnxGenAiPayload payload,
        IReadOnlyList<string> dependencyDirectories)
    {
        foreach (var directory in payload.NativeDirectories)
        {
            arguments.Add(NativeArgument);
            arguments.Add(directory);
        }

        // Dependency directories are trusted CUDA toolkit bins, not payload contents: they are added
        // to the loader search path the same way, but they never enter the payload's native-directory
        // set or its install record, so completeness and integrity stay about the archive alone.
        foreach (var directory in dependencyDirectories)
        {
            arguments.Add(NativeArgument);
            arguments.Add(directory);
        }
    }

    private static void AppendProvider(List<string> arguments, OnnxGenAiPayload payload)
    {
        if (payload.Tuple.ProviderKey is { Length: > 0 } provider)
        {
            arguments.Add(ProviderArgument);
            arguments.Add(provider);
            arguments.Add(DeviceArgument);
            arguments.Add("0");
        }
    }

    private static (Model Model, Tokenizer Tokenizer) Load(OnnxGenAiWorkerArguments parsed)
    {
        using var config = new Config(parsed.ModelDirectory);

        if (parsed.ProviderKey is { Length: > 0 } provider)
        {
            // The exact sequence the verified proof used: clear the model's own provider list, put
            // the chosen one on, and pin the device. enable_cuda_graph=0 matches the measurement.
            config.ClearProviders();
            config.AppendProvider(provider);
            config.SetProviderOption(provider, "device_id", parsed.DeviceId.ToString(CultureInfo.InvariantCulture));

            if (string.Equals(provider, "cuda", StringComparison.Ordinal))
            {
                config.SetProviderOption(provider, "enable_cuda_graph", "0");
            }
        }

        var model = new Model(config);
        var tokenizer = new Tokenizer(model);
        return (model, tokenizer);
    }

    private static (IReadOnlyDictionary<string, ulong>? Memory, bool Known) MeasureLoad(
        NvmlDeviceMemory? before,
        NvmlDeviceMemory? after)
    {
        // A before/after NVML free-memory delta around the load. WDDM does not expose per-process
        // device usage, so this whole-device delta is the only measurement available - and it is a
        // measurement, not a prediction, when it is positive. A missing NVML reading or a
        // non-positive delta (another process freed memory in the window) is reported as unknown
        // rather than as zero: the two are different statements, and the scheduler treats an unknown
        // footprint differently from a measured zero.
        if (before is { } b && after is { } a && b.FreeBytes > a.FreeBytes)
        {
            return (new Dictionary<string, ulong> { [NvmlMemory.CanonicalDeviceId] = b.FreeBytes - a.FreeBytes }, true);
        }

        return (null, false);
    }

    private static OnnxGenAiResponseFrame Startup(InferenceErrorKind kind, string message, string detail) =>
        new()
        {
            ProtocolVersion = OnnxGenAiFrames.ProtocolVersion,
            Type = OnnxGenAiFrames.StartupFailed,
            Error = new OnnxGenAiErrorDto { Kind = kind.ToString(), Message = message, Detail = detail },
        };

    internal static void WriteLine(TextWriter writer, string line)
    {
        // stdout carries protocol only, one frame per line, flushed so the parent sees it promptly.
        lock (writer)
        {
            writer.Write(line);
            writer.Write('\n');
            writer.Flush();
        }
    }
}

/// <summary>The launch arguments a worker was started with.</summary>
/// <param name="NativeDirectories">Directories to add to the loader search path, in order.</param>
/// <param name="ModelDirectory">The model directory to load, or empty in probe mode.</param>
/// <param name="ProviderKey">The execution provider to append, or null for the CPU default.</param>
/// <param name="DeviceId">The device id to pin the provider to.</param>
/// <param name="ContextLength">The context length, or null for the model's own.</param>
/// <param name="Probe">Whether the worker runs as a hardware probe rather than a model server.</param>
internal sealed record OnnxGenAiWorkerArguments(
    IReadOnlyList<string> NativeDirectories,
    string ModelDirectory,
    string? ProviderKey,
    int DeviceId,
    int? ContextLength,
    bool Probe)
{
    public static OnnxGenAiWorkerArguments Parse(string[] args)
    {
        var natives = new List<string>();
        string? model = null;
        string? provider = null;
        var device = 0;
        int? context = null;
        var probe = false;

        for (var index = 1; index < args.Length; index++)
        {
            switch (args[index])
            {
                case "--probe":
                    probe = true;
                    break;
                case "--native" when index + 1 < args.Length:
                    natives.Add(args[++index]);
                    break;
                case "--model" when index + 1 < args.Length:
                    model = args[++index];
                    break;
                case "--provider" when index + 1 < args.Length:
                    provider = args[++index];
                    break;
                case "--device" when index + 1 < args.Length:
                    var rawDevice = args[++index];
                    if (!int.TryParse(rawDevice, NumberStyles.Integer, CultureInfo.InvariantCulture, out device) || device < 0)
                    {
                        throw new ArgumentException($"Invalid --device value '{rawDevice}'; expected a non-negative integer.");
                    }

                    break;
                case "--ctx" when index + 1 < args.Length:
                    var rawContext = args[++index];
                    if (!int.TryParse(rawContext, NumberStyles.Integer, CultureInfo.InvariantCulture, out var parsedContext) || parsedContext <= 0)
                    {
                        throw new ArgumentException($"Invalid --ctx value '{rawContext}'; expected a positive integer.");
                    }

                    context = parsedContext;
                    break;
                default:
                    throw new ArgumentException($"Unrecognised worker argument '{args[index]}'.");
            }
        }

        if (!probe && model is not { Length: > 0 })
        {
            throw new ArgumentException("The worker was launched without a --model directory.");
        }

        return new OnnxGenAiWorkerArguments(natives, model ?? string.Empty, provider, device, context, probe);
    }
}
