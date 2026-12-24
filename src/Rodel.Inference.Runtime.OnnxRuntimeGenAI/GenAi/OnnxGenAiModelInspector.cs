// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Text.Json;

namespace Rodel.Inference.Runtime.Onnx;

/// <summary>
/// What reading an ONNX Runtime GenAI model directory yielded, beyond the shared
/// <see cref="ModelInfo"/>.
/// </summary>
/// <param name="Info">The static facts, in the shape the scheduler and estimator consume.</param>
/// <param name="Directory">The model directory that was read.</param>
/// <param name="ConfigPath">The <c>genai_config.json</c> that was read.</param>
/// <param name="DecoderPath">The decoder ONNX file the config names.</param>
/// <param name="DeclaredIrVersion">
/// The ONNX IR version the decoder file declares, read from its first bytes, or null when it could
/// not be read. Compared against a runtime's measured IR ceiling before a worker is launched.
/// </param>
/// <param name="RequiredProvider">
/// The execution provider the model's <c>genai_config.json</c> requires — <c>cuda</c>, a vendor NPU
/// provider, or null for a CPU/empty model. It decides which payload family may serve the model, and
/// lets an unsupported provider be refused before any payload is fetched.
/// </param>
internal sealed record OnnxGenAiModelDescriptor(
    ModelInfo Info,
    string Directory,
    string ConfigPath,
    string DecoderPath,
    int? DeclaredIrVersion,
    string? RequiredProvider);

/// <summary>
/// Reads an ONNX Runtime GenAI model directory into static facts, without loading native code.
/// </summary>
/// <remarks>
/// <para>
/// Everything here is a file read: the <c>genai_config.json</c> geometry and the decoder's first
/// bytes. Loading ONNX Runtime to inspect a model is exactly what ADR 0001 D2 forbids in the process
/// that supervises everything, so the inspector deliberately never constructs a native
/// <c>Model</c> — the geometry the estimator needs is declared in the config, and the IR version is
/// the first field of the ONNX file.
/// </para>
/// <para>
/// <b>Missing geometry fails clearly; it never estimates zero.</b> A hyperparameter absent or
/// non-positive would silently predict a model needing no cache, which is worse than a refusal — so
/// each required field is checked and named.
/// </para>
/// </remarks>
internal static class OnnxGenAiModelInspector
{
    /// <summary>The config file every ONNX Runtime GenAI model carries.</summary>
    public const string ConfigFileName = "genai_config.json";

    /// <summary>The tokenizer config whose chat template decides the chat capability.</summary>
    public const string TokenizerConfigFileName = "tokenizer_config.json";

    /// <summary>
    /// Reads a model directory.
    /// </summary>
    /// <param name="directory">The ONNX Runtime GenAI model directory.</param>
    /// <returns>The model's static facts and the paths the runtime needs.</returns>
    /// <exception cref="DirectoryNotFoundException">The directory does not exist.</exception>
    /// <exception cref="FileNotFoundException">There is no <c>genai_config.json</c>.</exception>
    /// <exception cref="InvalidDataException">The config is unreadable or missing required geometry.</exception>
    public static OnnxGenAiModelDescriptor Read(string directory)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(directory);

        if (!Directory.Exists(directory))
        {
            throw new DirectoryNotFoundException(
                $"The ONNX Runtime GenAI model directory '{directory}' does not exist.");
        }

        var configPath = FindConfig(directory)
            ?? throw new FileNotFoundException(
                $"'{directory}' is not an ONNX Runtime GenAI model: it contains no {ConfigFileName} "
                + "at its root. The directory the artifacts point at must itself be the model root, "
                + "not a parent holding one or more model subdirectories.");

        var modelRoot = directory;

        OnnxGenAiConfigDto? config;
        try
        {
            using var file = File.OpenRead(configPath);
            config = JsonSerializer.Deserialize(file, OnnxGenAiConfigJsonContext.Default.OnnxGenAiConfigDto);
        }
        catch (JsonException failure)
        {
            throw new InvalidDataException($"'{configPath}' is not valid JSON: {failure.Message}", failure);
        }

        var model = config?.Model
            ?? throw new InvalidDataException($"'{configPath}' has no 'model' section.");
        var decoder = model.Decoder
            ?? throw new InvalidDataException($"'{configPath}' has no 'model.decoder' section.");

        var architecture = Require(model.Type, "model.type", configPath);
        var contextLength = RequirePositive(model.ContextLength, "model.context_length", configPath);
        var blockCount = RequirePositive(decoder.NumHiddenLayers, "model.decoder.num_hidden_layers", configPath);
        var hiddenSize = RequirePositive(decoder.HiddenSize, "model.decoder.hidden_size", configPath);
        var kvHeads = RequirePositive(decoder.NumKeyValueHeads, "model.decoder.num_key_value_heads", configPath);
        var headSize = RequirePositive(decoder.HeadSize, "model.decoder.head_size", configPath);
        var decoderFilename = Require(decoder.Filename, "model.decoder.filename", configPath);

        var decoderPath = Path.Combine(modelRoot, decoderFilename);
        if (!File.Exists(decoderPath))
        {
            throw new InvalidDataException(
                $"'{configPath}' names decoder file '{decoderFilename}', which is not present in '{modelRoot}'.");
        }

        // Key and value cost, summed across every attention block, per token. The whole decoder
        // attends over the full context here - ONNX Runtime GenAI does not expose hybrid or
        // sliding-window geometry in genai_config.json - so AttentionLayerCount equals BlockCount and
        // there is no sliding cache to charge separately.
        var kvElementsPerToken = 2UL * (ulong)blockCount * (ulong)kvHeads * (ulong)headSize;

        var info = new ModelInfo(
            Architecture: architecture,

            // Not fabricated. The config carries neither a quantization scheme nor a parameter count,
            // and inventing either would be a fact this backend cannot actually know.
            Quantization: null,
            ParameterCount: null,
            TrainedContextLength: contextLength,
            Capabilities: DeriveCapabilities(modelRoot),
            FileSizeBytes: TotalSize(modelRoot),
            BlockCount: blockCount,
            EmbeddingLength: hiddenSize,
            KvElementsPerToken: kvElementsPerToken,
            SwaKvElementsPerToken: 0,
            SlidingWindow: 0,
            KeyLength: headSize,
            ValueLength: headSize,
            HeadCountKv: kvHeads,
            AttentionLayerCount: blockCount,
            SlidingLayerCount: 0,
            RecurrentStateBytes: 0);

        return new OnnxGenAiModelDescriptor(
            info,
            modelRoot,
            configPath,
            decoderPath,
            OnnxIrCeiling.ReadModelVersion(decoderPath),
            ReadRequiredProvider(decoder.SessionOptions));
    }

    /// <summary>
    /// Reads the execution provider a model requires from its decoder session options.
    /// </summary>
    /// <remarks>
    /// Each entry in <c>provider_options</c> is an object with a single key naming a provider, read
    /// in order, so the first names the model's primary requirement. An empty or absent list is a
    /// CPU model.
    /// </remarks>
    private static string? ReadRequiredProvider(OnnxGenAiSessionOptionsDto? sessionOptions)
    {
        if (sessionOptions?.ProviderOptions is not { Count: > 0 } options)
        {
            return null;
        }

        foreach (var option in options)
        {
            if (option.ValueKind != System.Text.Json.JsonValueKind.Object)
            {
                continue;
            }

            foreach (var property in option.EnumerateObject())
            {
                if (property.Name is { Length: > 0 })
                {
                    return property.Name;
                }
            }
        }

        return null;
    }

    /// <summary>
    /// Refuses a request this backend cannot serve, before a worker is launched.
    /// </summary>
    /// <param name="request">The request to check.</param>
    /// <returns>The reason it cannot be served, or null when it can.</returns>
    /// <remarks>
    /// Tools and media are declined <em>locally</em> rather than dropped silently. A model may well
    /// have a tool-use template, but this backend does not yet parse tool calls back out of the
    /// stream, and answering a tool-bearing request as if it had no tools would look like the model
    /// ignoring them. Media has no path at all in this text-generation slice.
    /// </remarks>
    public static string? DescribeUnsupported(InferenceRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);

        if (request.Tools is { Count: > 0 } || request.ToolChoice is ToolChoice.Required or ToolChoice.Named)
        {
            return "The ONNX Runtime GenAI backend does not support tool calling yet. "
                + "Retry without tools, or use the llama.cpp backend for this model.";
        }

        if (request.Sampling?.FrequencyPenalty is not null)
        {
            return "The ONNX Runtime GenAI backend does not support frequency_penalty. "
                + "Use repeat_penalty instead, or use the llama.cpp backend.";
        }

        if (request.Sampling?.ReasoningEffort is { Length: > 0 }
            || request.Sampling?.ReasoningBudgetTokens is not null)
        {
            return "Reasoning effort and budget controls require the llama.cpp backend.";
        }

        if (request.Constraint is not null)
        {
            return "The ONNX Runtime GenAI backend does not support constrained output yet.";
        }

        foreach (var message in request.Messages)
        {
            if (message.Role == ChatRole.Tool
                || message.ToolCallId is { Length: > 0 }
                || message.ToolCalls is { Count: > 0 })
            {
                return "The ONNX Runtime GenAI backend does not support historical tool calls or tool "
                    + "result messages yet. Retry without tool history, or use the llama.cpp backend for this model.";
            }

            foreach (var part in message.Content)
            {
                if (part is ContentPart.Image or ContentPart.Audio)
                {
                    return "The ONNX Runtime GenAI backend does not support image or audio input yet.";
                }
            }
        }

        return null;
    }

    private static ModelCapabilities DeriveCapabilities(string modelRoot)
    {
        // Raw completion always: a decoder can be prompted with plain text whether or not it carries
        // a chat template. Chat is claimed only when a tokenizer_config.json at the exact model root
        // declares a non-empty chat_template, because that template is what turns a conversation into
        // the prompt the model was trained to answer. A model with no template can still complete
        // text, so refusing to claim Completion would be wrong; claiming Chat without a template
        // advertises a capability the worker cannot honestly serve.
        //
        // Tools, vision, audio, embedding, reranking, structured output and a separate reasoning
        // channel remain deliberately unclaimed until they are implemented.
        var capabilities = ModelCapabilities.Completion;

        if (HasChatTemplate(modelRoot))
        {
            capabilities |= ModelCapabilities.Chat;
        }

        return capabilities;
    }

    private static bool HasChatTemplate(string modelRoot)
    {
        var path = Path.Combine(modelRoot, TokenizerConfigFileName);
        if (!File.Exists(path))
        {
            return false;
        }

        try
        {
            using var file = File.OpenRead(path);
            using var document = JsonDocument.Parse(file);

            if (!document.RootElement.TryGetProperty("chat_template", out var template))
            {
                return false;
            }

            // A string is the common form; some models declare a list of named templates. Either is
            // a chat template when it is non-empty.
            return template.ValueKind switch
            {
                JsonValueKind.String => !string.IsNullOrEmpty(template.GetString()),
                JsonValueKind.Array => template.GetArrayLength() > 0,
                _ => false,
            };
        }
        catch (Exception failure) when (failure is IOException or UnauthorizedAccessException or JsonException)
        {
            // An unreadable or malformed tokenizer config cannot establish a chat template, so the
            // model is completion-only rather than the inspection failing: the chat capability is a
            // claim, and the honest answer to "can it be shown" is no.
            return false;
        }
    }

    private static string? FindConfig(string directory)
    {
        // The directory the artifacts point at must itself be the model root. Recursing into
        // subdirectories and taking the first match would silently pick an arbitrary variant from a
        // parent that holds several models, loading something the caller did not name.
        var atRoot = Path.Combine(directory, ConfigFileName);
        return File.Exists(atRoot) ? atRoot : null;
    }

    private static ulong TotalSize(string directory)
    {
        ulong total = 0;
        foreach (var file in Directory.EnumerateFiles(directory, "*", SearchOption.AllDirectories))
        {
            try
            {
                // Open the file to read its length, so a file that cannot actually be read - locked
                // exclusively by another process, or access-denied - fails here rather than being
                // measured from metadata and silently trusted.
                using var stream = File.OpenRead(file);
                total += (ulong)stream.Length;
            }
            catch (Exception failure) when (failure is IOException or UnauthorizedAccessException)
            {
                // A file that cannot be measured is not left silently out of the total: the estimate
                // is the model's whole footprint, and omitting a file would under-count it and let a
                // model that does not fit be reported as one that does. Fail explicitly instead.
                throw new InvalidDataException(
                    $"The size of '{file}' could not be read, so the model's total footprint cannot "
                    + $"be established: {failure.Message}",
                    failure);
            }
        }

        return total;
    }

    private static string Require(string? value, string field, string configPath) =>
        value is { Length: > 0 }
            ? value
            : throw new InvalidDataException($"'{configPath}' is missing required field '{field}'.");

    private static int RequirePositive(int? value, string field, string configPath) =>
        value is > 0
            ? value.Value
            : throw new InvalidDataException(
                $"'{configPath}' is missing or has a non-positive '{field}' "
                + $"({value?.ToString(System.Globalization.CultureInfo.InvariantCulture) ?? "absent"}); "
                + "the model's geometry cannot be established.");
}
