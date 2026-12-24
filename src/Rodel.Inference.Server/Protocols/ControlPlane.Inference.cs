// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Routing;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Hosting.WindowsServices;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using Rodel.Inference.Core;
using Rodel.Inference.Runtime.LlamaCpp;
using System.Globalization;
using System.Net;
using System.Text;
using System.Text.Json;

namespace Rodel.Inference.Server;

/// <summary>The handlers that lease a worker: chat, messages, responses, embeddings and rerank.</summary>
internal static partial class ControlPlane
{
    /// <summary>
    /// Turns a caller's model name into a target, answering the caller when it cannot.
    /// </summary>
    /// <remarks>
    /// Shared by all five handlers rather than repeated in each, because the order a profile and a
    /// model are looked up in is exactly the kind of rule that comes to differ between five copies
    /// — and the symptom would be one protocol resolving a name differently from another.
    /// </remarks>
    /// <param name="http">The request, answered directly when resolution fails.</param>
    /// <param name="context">The stores to search.</param>
    /// <param name="modelName">The name as the caller wrote it.</param>
    /// <param name="purpose">What the worker will be built to do.</param>
    /// <param name="writeError">
    /// Renders a refusal in the protocol the request arrived on. Passed in rather than assumed,
    /// because the Anthropic surface has its own error envelope and answering it with the OpenAI
    /// one is a documented way to break its SDKs.
    /// </param>
    /// <param name="cancellationToken">Cancels reading.</param>
    /// <returns>The target, or null when the caller has already been answered.</returns>
    private static async Task<InferenceTarget?> ResolveTargetAsync(
        HttpContext http,
        CommandContext context,
        string modelName,
        WorkerPurpose purpose,
        Func<HttpContext, InferenceErrorKind, string, Task> writeError,
        CancellationToken cancellationToken)
    {
        TargetFailure? failure = null;
        var target = await TargetLocator
            .LocateAsync(context.Profiles, context.Store, modelName, found => failure = found, cancellationToken)
            .ConfigureAwait(false);

        if (target is not { } resolved)
        {
            await writeError(
                http,
                failure?.Invalid == true ? InferenceErrorKind.InvalidRequest : InferenceErrorKind.ModelNotFound,
                failure?.Message ?? $"'{modelName}' is not in the store.").ConfigureAwait(false);
            return null;
        }

        if (resolved.ValidatePurpose(purpose) is { } purposeRefusal)
        {
            await writeError(http, InferenceErrorKind.InvalidRequest, purposeRefusal)
                .ConfigureAwait(false);
            return null;
        }

        return resolved;
    }

    private readonly record struct PreparedGeneration(InferenceRequest Request, ModelLease Lease);

    /// <summary>
    /// Shared target resolution, profile application, multimodal capability check, and worker lease
    /// acquisition for text-generation surfaces without coupling their wire renderers.
    /// </summary>
    private static async Task<PreparedGeneration?> PrepareGenerationAsync(
        HttpContext http,
        ModelScheduler scheduler,
        IInferenceRuntime runtime,
        CommandContext context,
        string modelName,
        InferenceRequest request,
        Func<HttpContext, InferenceError, Task> writeError,
        CancellationToken cancellationToken)
    {
        http.Items[ModelKey] = modelName;

        if (await ResolveTargetAsync(
                http,
                context,
                modelName,
                WorkerPurpose.Generate,
                (ctx, kind, message) => writeError(ctx, new InferenceError(kind, message)),
                cancellationToken).ConfigureAwait(false) is not { } target)
        {
            return null;
        }

        var model = target.Model;

        // One call, before the streaming and non-streaming branches diverge, so the two shapes
        // cannot come to disagree about what the model was actually sent.
        request = target.Apply(request);
        var loadOptions = target.GetLoadOptions();

        if (await RefuseUnsupportedMediaAsync(request, model, loadOptions, runtime, cancellationToken)
            .ConfigureAwait(false) is { } unsupported)
        {
            await writeError(http, new InferenceError(InferenceErrorKind.InvalidRequest, unsupported))
                .ConfigureAwait(false);
            return null;
        }

        try
        {
            var lease = await scheduler
                .AcquireAsync(model.Id, model.Artifacts, loadOptions, cancellationToken)
                .ConfigureAwait(false);
            return new PreparedGeneration(request, lease);
        }
        catch (ModelLoadException failure)
        {
            await writeError(http, failure.Error).ConfigureAwait(false);
            return null;
        }
    }

    private static void PrepareSseResponse(HttpContext http)
    {
        http.Response.ContentType = "text/event-stream";

        // Proxies and browsers buffer by default, which turns a token stream into one delivery at
        // the end and looks exactly like the server not streaming at all.
        http.Response.Headers.CacheControl = "no-cache";
        http.Response.Headers["X-Accel-Buffering"] = "no";
    }

    /// <summary>
    /// Serves the rerank surface.
    /// </summary>
    /// <remarks>
    /// The one capability ollama does not have at all — ollama/ollama#3368 has run for two years
    /// with no implementation, and applications that need a reranker switch backends for it. The
    /// backend does have one, behind a flag that makes a reranking process a third kind of worker.
    /// </remarks>
    private static async Task RerankAsync(
        HttpContext http,
        ModelScheduler scheduler,
        LlamaCppRuntime runtime,
        CommandContext context,
        CancellationToken cancellationToken)
    {
        RerankRequestDto? body;
        try
        {
            body = await JsonSerializer
                .DeserializeAsync(http.Request.Body, RerankJson.Request, cancellationToken)
                .ConfigureAwait(false);
        }
        catch (JsonException failure)
        {
            await WriteErrorAsync(http, InferenceErrorKind.InvalidRequest, failure.Message).ConfigureAwait(false);
            return;
        }

        if (body?.Model is not { Length: > 0 } modelName)
        {
            await WriteErrorAsync(http, InferenceErrorKind.InvalidRequest, "'model' is required.")
                .ConfigureAwait(false);
            return;
        }

        var (request, rejection) = RerankTranslator.Read(body);
        if (rejection is not null || request is null)
        {
            await WriteErrorAsync(http, InferenceErrorKind.InvalidRequest, rejection ?? "Invalid request.")
                .ConfigureAwait(false);
            return;
        }

        http.Items[ModelKey] = modelName;

        if (await ResolveTargetAsync(http, context, modelName, WorkerPurpose.Rerank, WriteErrorAsync, cancellationToken)
                .ConfigureAwait(false) is not { } target)
        {
            return;
        }

        var model = target.Model;

        // Refused before a worker is launched, because the failure otherwise is not a failure: a
        // model with no classification head still produces a number for every document, and the
        // caller cannot tell that its ranking is noise. This is the whole reason the capability is
        // detected from the tensor names rather than assumed.
        var info = await runtime.InspectModelAsync(model.Artifacts, cancellationToken).ConfigureAwait(false);
        if (!info.Capabilities.HasFlag(ModelCapabilities.Reranking))
        {
            await WriteErrorAsync(
                http,
                InferenceErrorKind.InvalidRequest,
                $"'{modelName}' is not a reranker: it carries no classification head, so any score "
                    + "it produced would be meaningless. Use a cross-encoder such as "
                    + "bge-reranker-v2-m3.").ConfigureAwait(false);
            return;
        }

        // A third residency for the same model, for the same reason an embedding worker is a second
        // one: the backend flag restricts the process to this job.
        var options = target.GetLoadOptions(WorkerPurpose.Rerank);

        ModelLease lease;
        try
        {
            lease = await scheduler
                .AcquireAsync(model.Id, model.Artifacts, options, cancellationToken)
                .ConfigureAwait(false);
        }
        catch (ModelLoadException failure)
        {
            await WriteErrorAsync(http, failure.Error).ConfigureAwait(false);
            return;
        }

        using (lease)
        {
            RerankResult result;
            try
            {
                result = await lease.Worker.RerankAsync(request, cancellationToken).ConfigureAwait(false);
            }
            catch (InvalidOperationException failure)
            {
                await WriteErrorAsync(http, InferenceErrorKind.Internal, failure.Message).ConfigureAwait(false);
                return;
            }

            if (body.IsTextEmbeddingsInference)
            {
                await WriteJsonAsync(
                    http,
                    RerankTranslator.WriteTei(result, body),
                    RerankJson.TeiResponse).ConfigureAwait(false);

                return;
            }

            await WriteJsonAsync(
                http,
                RerankTranslator.Write(result, body, modelName),
                RerankJson.Response).ConfigureAwait(false);
        }
    }

    private static async Task EmbedAsync(
        HttpContext http,
        ModelScheduler scheduler,
        CommandContext context,
        CancellationToken cancellationToken)
    {
        EmbeddingsRequestDto? body;
        try
        {
            body = await JsonSerializer
                .DeserializeAsync(http.Request.Body, EmbeddingsJson.Request, cancellationToken)
                .ConfigureAwait(false);
        }
        catch (JsonException failure)
        {
            await WriteErrorAsync(http, InferenceErrorKind.InvalidRequest, failure.Message).ConfigureAwait(false);
            return;
        }

        if (body?.Model is not { Length: > 0 } modelName)
        {
            await WriteErrorAsync(http, InferenceErrorKind.InvalidRequest, "'model' is required.")
                .ConfigureAwait(false);
            return;
        }

        var (request, format, rejection) = OpenAiEmbeddingsTranslator.Read(body);
        if (rejection is not null || request is null)
        {
            await WriteErrorAsync(http, InferenceErrorKind.InvalidRequest, rejection ?? "Invalid request.")
                .ConfigureAwait(false);
            return;
        }

        http.Items[ModelKey] = modelName;

        if (await ResolveTargetAsync(http, context, modelName, WorkerPurpose.Embed, WriteErrorAsync, cancellationToken)
                .ConfigureAwait(false) is not { } target)
        {
            return;
        }

        var model = target.Model;

        // A different worker from the chat one, even for the same model: the backend is launched
        // with a flag that restricts the process to embeddings.
        var options = target.GetLoadOptions(WorkerPurpose.Embed);

        ModelLease lease;
        try
        {
            lease = await scheduler
                .AcquireAsync(model.Id, model.Artifacts, options, cancellationToken)
                .ConfigureAwait(false);
        }
        catch (ModelLoadException failure)
        {
            await WriteErrorAsync(http, failure.Error).ConfigureAwait(false);
            return;
        }

        using (lease)
        {
            EmbeddingResult result;
            try
            {
                result = await lease.Worker.EmbedAsync(request, cancellationToken).ConfigureAwait(false);
            }
            catch (InvalidOperationException failure)
            {
                await WriteErrorAsync(http, InferenceErrorKind.Internal, failure.Message).ConfigureAwait(false);
                return;
            }

            http.Response.ContentType = "application/json";
            await OpenAiEmbeddingsTranslator.WriteResponseAsync(
                http.Response.BodyWriter,
                result,
                modelName,
                format,
                cancellationToken).ConfigureAwait(false);
        }
    }

    /// <summary>
    /// Refuses media a model cannot accept, before a worker is launched.
    /// </summary>
    /// <param name="request">The canonical request, already parsed.</param>
    /// <param name="model">The stored model, with the projector it was pulled with.</param>
    /// <param name="loadOptions">The effective load options for this target, including any profile projector setting.</param>
    /// <param name="runtime">The backend, which knows how to read a model's modalities.</param>
    /// <param name="cancellationToken">Cancels the inspection.</param>
    /// <returns>The refusal, or null when the request may proceed.</returns>
    /// <remarks>
    /// <para>
    /// Refused here rather than downstream, for the same reason a rerank request for a model with
    /// no classification head is: by the time the worker answers, several seconds and a device
    /// allocation have been spent on a request that was never going to work. Upstream's own answer
    /// is worse than late — <c>llama-server</c> reports "image input is not supported" as HTTP
    /// <b>500</b> <c>server_error</c>, which tells a client its own request was the server's fault.
    /// </para>
    /// <para>
    /// The inspection happens only when the request actually carries media, so a text conversation
    /// pays nothing for this.
    /// </para>
    /// </remarks>
    private static async Task<string?> RefuseUnsupportedMediaAsync(
        InferenceRequest request,
        LocatedModel model,
        ModelLoadOptions loadOptions,
        IInferenceRuntime runtime,
        CancellationToken cancellationToken)
    {
        var images = false;
        var audio = false;

        foreach (var message in request.Messages)
        {
            foreach (var part in message.Content)
            {
                images |= part is ContentPart.Image;
                audio |= part is ContentPart.Audio;
            }
        }

        if (!images && !audio)
        {
            return null;
        }

        if (loadOptions.ProjectorMode == ProjectorMode.Disabled)
        {
            return $"'{model.Id.Name}' cannot accept "
                + (images ? "images" : "audio")
                + " because the selected profile disables the multimodal projector (projector: off).";
        }

        if (model.Artifacts.Format == ModelArtifactFormat.OnnxGenAiDirectory)
        {
            // The ONNX Runtime GenAI backend has no media path in this slice, and its directory
            // cannot be read by the GGUF inspector below. Refuse here with a precise reason.
            return $"'{model.Id.Name}' cannot accept "
                + (images ? "images" : "audio")
                + ": the ONNX Runtime GenAI backend does not support media input yet. "
                + "Use the llama.cpp backend for a multimodal model.";
        }

        var info = await runtime.InspectModelAsync(model.Artifacts, cancellationToken).ConfigureAwait(false);

        if (images && !info.Capabilities.HasFlag(ModelCapabilities.Vision))
        {
            return model.Artifacts.HasProjector
                ? $"'{model.Id.Name}' has a projector, but it carries no vision encoder, so it "
                    + "cannot read an image."
                : $"'{model.Id.Name}' cannot read images: it was pulled without a multimodal "
                    + "projector. Pull a repository that publishes an 'mmproj-*.gguf' beside its "
                    + "weights.";
        }

        if (audio && !info.Capabilities.HasFlag(ModelCapabilities.Audio))
        {
            return model.Artifacts.HasProjector
                ? $"'{model.Id.Name}' has a projector, but it carries no audio encoder, so it "
                    + "cannot listen to a recording."
                : $"'{model.Id.Name}' cannot accept audio: it was pulled without a multimodal "
                    + "projector.";
        }

        return null;
    }

    private static async Task ChatAsync(
        HttpContext http,
        ModelScheduler scheduler,
        IInferenceRuntime runtime,
        CommandContext context,
        CancellationToken cancellationToken)
    {
        ChatCompletionRequestDto? body;
        try
        {
            body = await JsonSerializer
                .DeserializeAsync(
                    http.Request.Body,
                    OpenAiJson.Request,
                    cancellationToken)
                .ConfigureAwait(false);
        }
        catch (JsonException failure)
        {
            await WriteErrorAsync(http, InferenceErrorKind.InvalidRequest, failure.Message).ConfigureAwait(false);
            return;
        }

        if (body is null)
        {
            await WriteErrorAsync(http, InferenceErrorKind.InvalidRequest, "A request body is required.")
                .ConfigureAwait(false);
            return;
        }

        if (body.Model is not { Length: > 0 } modelName)
        {
            await WriteErrorAsync(http, InferenceErrorKind.InvalidRequest, "'model' is required.")
                .ConfigureAwait(false);
            return;
        }

        var (request, rejection) = OpenAiChatTranslator.ToInferenceRequest(body);
        if (rejection is not null || request is null)
        {
            await WriteErrorAsync(http, InferenceErrorKind.InvalidRequest, rejection ?? "Invalid request.")
                .ConfigureAwait(false);
            return;
        }

        if (await PrepareGenerationAsync(
                http,
                scheduler,
                runtime,
                context,
                modelName,
                request,
                WriteErrorAsync,
                cancellationToken).ConfigureAwait(false) is not { } prepared)
        {
            return;
        }

        // The lease is held for the whole response, which is what stops the scheduler evicting the
        // worker out from under a request that is still streaming.
        using (prepared.Lease)
        {
            var responseId = "chatcmpl-" + Guid.NewGuid().ToString("N");
            var created = DateTimeOffset.UtcNow.ToUnixTimeSeconds();

            if (body.Stream)
            {
                PrepareSseResponse(http);
                await OpenAiChatTranslator.WriteStreamAsync(
                    prepared.Lease.Worker.InferAsync(prepared.Request, cancellationToken),
                    http.Response.BodyWriter,
                    responseId,
                    modelName,
                    created,
                    body.StreamOptions?.IncludeUsage ?? false,
                    cancellationToken).ConfigureAwait(false);

                return;
            }

            var accumulator = OpenAiChatTranslator.CreateAccumulator(responseId, modelName, created);
            await foreach (var evt in prepared.Lease.Worker.InferAsync(prepared.Request, cancellationToken).ConfigureAwait(false))
            {
                if (!accumulator.Accept(evt))
                {
                    break;
                }
            }

            var (completion, failure) = accumulator.Complete();
            if (failure is not null || completion is null)
            {
                await WriteErrorAsync(
                    http,
                    failure ?? new InferenceError(
                        InferenceErrorKind.Internal,
                        "The worker produced no response.")).ConfigureAwait(false);
                return;
            }

            await WriteJsonAsync(http, completion, OpenAiJson.Completion)
                .ConfigureAwait(false);
        }
    }

    /// <summary>
    /// Serves the Anthropic Messages surface.
    /// </summary>
    /// <remarks>
    /// Deliberately a sibling of <see cref="ChatAsync"/> rather than a conversion into it.
    /// llama.cpp rewrites an Anthropic request into an OpenAI one and renders the result back,
    /// which makes every Anthropic behaviour a function of what survives a round trip through a
    /// second wire format. Both surfaces here read into the canonical request and render from the
    /// canonical stream, so neither is defined in terms of the other.
    /// </remarks>
    private static async Task MessagesAsync(
        HttpContext http,
        ModelScheduler scheduler,
        IInferenceRuntime runtime,
        CommandContext context,
        CancellationToken cancellationToken)
    {
        AnthropicMessagesRequestDto? body;
        try
        {
            body = await JsonSerializer
                .DeserializeAsync(http.Request.Body, AnthropicJson.Request, cancellationToken)
                .ConfigureAwait(false);
        }
        catch (JsonException failure)
        {
            await WriteMessagesErrorAsync(http, InferenceErrorKind.InvalidRequest, failure.Message)
                .ConfigureAwait(false);
            return;
        }

        if (body is null)
        {
            await WriteMessagesErrorAsync(http, InferenceErrorKind.InvalidRequest, "A request body is required.")
                .ConfigureAwait(false);
            return;
        }

        if (body.Model is not { Length: > 0 } modelName)
        {
            await WriteMessagesErrorAsync(http, InferenceErrorKind.InvalidRequest, "'model' is required.")
                .ConfigureAwait(false);
            return;
        }

        var (request, rejection) = AnthropicMessagesTranslator.ToInferenceRequest(body);
        if (rejection is not null || request is null)
        {
            await WriteMessagesErrorAsync(http, InferenceErrorKind.InvalidRequest, rejection ?? "Invalid request.")
                .ConfigureAwait(false);
            return;
        }

        if (await PrepareGenerationAsync(
                http,
                scheduler,
                runtime,
                context,
                modelName,
                request,
                WriteMessagesErrorAsync,
                cancellationToken).ConfigureAwait(false) is not { } prepared)
        {
            return;
        }

        using (prepared.Lease)
        {
            var responseId = "msg_" + Guid.NewGuid().ToString("N");

            if (body.Stream)
            {
                PrepareSseResponse(http);
                await AnthropicMessagesTranslator.WriteStreamAsync(
                    prepared.Lease.Worker.InferAsync(prepared.Request, cancellationToken),
                    http.Response.BodyWriter,
                    responseId,
                    modelName,
                    cancellationToken).ConfigureAwait(false);

                return;
            }

            var accumulator = AnthropicMessagesTranslator.CreateAccumulator(responseId, modelName);
            await foreach (var evt in prepared.Lease.Worker.InferAsync(prepared.Request, cancellationToken).ConfigureAwait(false))
            {
                if (!accumulator.Accept(evt))
                {
                    break;
                }
            }

            var (message, failure) = accumulator.Complete();
            if (failure is not null || message is null)
            {
                await WriteMessagesErrorAsync(
                    http,
                    failure ?? new InferenceError(
                        InferenceErrorKind.Internal,
                        "The worker produced no response.")).ConfigureAwait(false);
                return;
            }

            await WriteJsonAsync(http, message, AnthropicJson.Message).ConfigureAwait(false);
        }
    }

    /// <summary>
    /// Serves the OpenAI Responses surface.
    /// </summary>
    /// <remarks>
    /// A third sibling of <see cref="ChatAsync"/> and <see cref="MessagesAsync"/>, reading into the
    /// canonical request and rendering from the canonical stream. llama.cpp implements this surface
    /// by rewriting the request into a Chat one and rendering the Chat result back
    /// (<c>server_chat_convert_responses_to_chatcmpl</c>), which is why the four fields the
    /// specification requires on every streamed event have nowhere to come from.
    /// </remarks>
    private static async Task ResponsesAsync(
        HttpContext http,
        ModelScheduler scheduler,
        IInferenceRuntime runtime,
        CommandContext context,
        CancellationToken cancellationToken)
    {
        ResponsesRequestDto? body;
        try
        {
            body = await JsonSerializer
                .DeserializeAsync(http.Request.Body, ResponsesJson.Request, cancellationToken)
                .ConfigureAwait(false);
        }
        catch (JsonException failure)
        {
            await WriteErrorAsync(http, InferenceErrorKind.InvalidRequest, failure.Message).ConfigureAwait(false);
            return;
        }

        if (body is null)
        {
            await WriteErrorAsync(http, InferenceErrorKind.InvalidRequest, "A request body is required.")
                .ConfigureAwait(false);
            return;
        }

        // Required here even though the specification leaves it optional: the hosted API can infer
        // a model from a stored conversation, and a local daemon serving whatever is in its store
        // has nothing to infer from.
        if (body.Model is not { Length: > 0 } modelName)
        {
            await WriteErrorAsync(http, InferenceErrorKind.InvalidRequest, "'model' is required.")
                .ConfigureAwait(false);
            return;
        }

        var responseId = "resp_" + Guid.NewGuid().ToString("N");
        var createdAt = DateTimeOffset.UtcNow.ToUnixTimeSeconds();

        var (request, envelope, rejection) = ResponsesTranslator
            .ToInferenceRequest(body, responseId, createdAt);

        if (rejection is not null || request is null || envelope is null)
        {
            await WriteErrorAsync(http, InferenceErrorKind.InvalidRequest, rejection ?? "Invalid request.")
                .ConfigureAwait(false);
            return;
        }

        if (await PrepareGenerationAsync(
                http,
                scheduler,
                runtime,
                context,
                modelName,
                request,
                WriteErrorAsync,
                cancellationToken).ConfigureAwait(false) is not { } prepared)
        {
            return;
        }

        using (prepared.Lease)
        {
            if (body.Stream)
            {
                PrepareSseResponse(http);
                await ResponsesTranslator.WriteStreamAsync(
                    prepared.Lease.Worker.InferAsync(prepared.Request, cancellationToken),
                    http.Response.BodyWriter,
                    envelope,
                    cancellationToken).ConfigureAwait(false);

                return;
            }

            var accumulator = ResponsesTranslator.CreateAccumulator(envelope);
            await foreach (var evt in prepared.Lease.Worker.InferAsync(prepared.Request, cancellationToken).ConfigureAwait(false))
            {
                if (!accumulator.Accept(evt))
                {
                    break;
                }
            }

            var (response, failure) = accumulator.Complete();
            if (failure is not null || response is null)
            {
                await WriteErrorAsync(
                    http,
                    failure ?? new InferenceError(
                        InferenceErrorKind.Internal,
                        "The worker produced no response.")).ConfigureAwait(false);
                return;
            }

            await WriteJsonAsync(http, response, ResponsesJson.Response).ConfigureAwait(false);
        }
    }
}
