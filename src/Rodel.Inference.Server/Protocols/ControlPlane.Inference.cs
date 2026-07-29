using System.Globalization;
using System.Net;
using System.Text;
using System.Text.Json;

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

namespace Rodel.Inference.Server;

/// <summary>The handlers that lease a worker: chat, messages, responses, embeddings and rerank.</summary>
internal static partial class ControlPlane
{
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

        var located = await ModelLocator.LocateAsync(context.Store, modelName, cancellationToken)
            .ConfigureAwait(false);

        if (located is not { } model)
        {
            await WriteErrorAsync(
                http,
                InferenceErrorKind.ModelNotFound,
                $"'{modelName}' is not in the store. {ModelLocator.DescribeHowToGet(modelName)}")
                .ConfigureAwait(false);
            return;
        }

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
        var options = new ModelLoadOptions { Purpose = WorkerPurpose.Rerank };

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

        var located = await ModelLocator.LocateAsync(context.Store, modelName, cancellationToken)
            .ConfigureAwait(false);

        if (located is not { } model)
        {
            await WriteErrorAsync(
                http,
                InferenceErrorKind.ModelNotFound,
                $"'{modelName}' is not in the store. {ModelLocator.DescribeHowToGet(modelName)}")
                .ConfigureAwait(false);
            return;
        }

        // A different worker from the chat one, even for the same model: the backend is launched
        // with a flag that restricts the process to embeddings.
        var options = new ModelLoadOptions { Purpose = WorkerPurpose.Embed };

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

            await WriteJsonAsync(
                http,
                OpenAiEmbeddingsTranslator.Write(result, modelName, format),
                EmbeddingsJson.Response).ConfigureAwait(false);
        }
    }

    /// <summary>
    /// Refuses media a model cannot accept, before a worker is launched.
    /// </summary>
    /// <param name="request">The canonical request, already parsed.</param>
    /// <param name="model">The stored model, with the projector it was pulled with.</param>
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

        http.Items[ModelKey] = modelName;

        var located = await ModelLocator.LocateAsync(context.Store, modelName, cancellationToken)
            .ConfigureAwait(false);

        if (located is not { } model)
        {
            await WriteErrorAsync(
                http,
                InferenceErrorKind.ModelNotFound,
                $"'{modelName}' is not in the store. {ModelLocator.DescribeHowToGet(modelName)}")
                .ConfigureAwait(false);
            return;
        }

        if (await RefuseUnsupportedMediaAsync(request, model, runtime, cancellationToken)
            .ConfigureAwait(false) is { } unsupported)
        {
            await WriteErrorAsync(http, InferenceErrorKind.InvalidRequest, unsupported).ConfigureAwait(false);
            return;
        }

        ModelLease lease;
        try
        {
            lease = await scheduler
                .AcquireAsync(model.Id, model.Artifacts, new ModelLoadOptions(), cancellationToken)
                .ConfigureAwait(false);
        }
        catch (ModelLoadException failure)
        {
            await WriteErrorAsync(http, failure.Error).ConfigureAwait(false);
            return;
        }

        // The lease is held for the whole response, which is what stops the scheduler evicting the
        // worker out from under a request that is still streaming.
        using (lease)
        {
            var responseId = "chatcmpl-" + Guid.NewGuid().ToString("N");
            var created = DateTimeOffset.UtcNow.ToUnixTimeSeconds();

            if (body.Stream)
            {
                await StreamAsync(
                    http,
                    OpenAiChatTranslator.ToStream(
                        lease.Worker.InferAsync(request, cancellationToken),
                        responseId,
                        modelName,
                        created,
                        body.StreamOptions?.IncludeUsage ?? false,
                        cancellationToken),
                    cancellationToken).ConfigureAwait(false);

                return;
            }

            var events = new List<InferenceEvent>();
            await foreach (var evt in lease.Worker.InferAsync(request, cancellationToken).ConfigureAwait(false))
            {
                events.Add(evt);
            }

            var (completion, failure) = OpenAiChatTranslator.ToCompletion(events, responseId, modelName, created);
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
    /// Writes an SSE response, one frame at a time.
    /// </summary>
    /// <param name="http">The response to write to.</param>
    /// <param name="frames">Already-terminated frames, produced by a protocol translator.</param>
    /// <param name="cancellationToken">Stops writing when the client goes away.</param>
    /// <returns>A task that completes when the stream ends.</returns>
    /// <remarks>
    /// Takes a frame sequence rather than a request, so every protocol surface streams through one
    /// implementation. The parts that are easy to get wrong — flushing per frame, and the buffering
    /// header — are then got wrong or right once rather than once per protocol.
    /// </remarks>
    private static async Task StreamAsync(
        HttpContext http,
        IAsyncEnumerable<string> frames,
        CancellationToken cancellationToken)
    {
        http.Response.ContentType = "text/event-stream";

        // Proxies and browsers buffer by default, which turns a token stream into one delivery at
        // the end and looks exactly like the server not streaming at all.
        http.Response.Headers.CacheControl = "no-cache";
        http.Response.Headers["X-Accel-Buffering"] = "no";

        var writer = new StreamWriter(http.Response.Body, new UTF8Encoding(false));
        await using (writer.ConfigureAwait(false))
        {
            await foreach (var frame in frames.WithCancellation(cancellationToken).ConfigureAwait(false))
            {
                await writer.WriteAsync(frame).ConfigureAwait(false);

                // Flushed per frame: buffering is what makes a stream arrive all at once.
                await writer.FlushAsync(cancellationToken).ConfigureAwait(false);
            }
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

        http.Items[ModelKey] = modelName;

        var located = await ModelLocator.LocateAsync(context.Store, modelName, cancellationToken)
            .ConfigureAwait(false);

        if (located is not { } model)
        {
            await WriteMessagesErrorAsync(
                http,
                InferenceErrorKind.ModelNotFound,
                $"'{modelName}' is not in the store. {ModelLocator.DescribeHowToGet(modelName)}")
                .ConfigureAwait(false);
            return;
        }

        if (await RefuseUnsupportedMediaAsync(request, model, runtime, cancellationToken)
            .ConfigureAwait(false) is { } unsupported)
        {
            await WriteMessagesErrorAsync(http, InferenceErrorKind.InvalidRequest, unsupported)
                .ConfigureAwait(false);
            return;
        }

        ModelLease lease;
        try
        {
            lease = await scheduler
                .AcquireAsync(model.Id, model.Artifacts, new ModelLoadOptions(), cancellationToken)
                .ConfigureAwait(false);
        }
        catch (ModelLoadException failure)
        {
            await WriteMessagesErrorAsync(http, failure.Error).ConfigureAwait(false);
            return;
        }

        using (lease)
        {
            var responseId = "msg_" + Guid.NewGuid().ToString("N");

            if (body.Stream)
            {
                await StreamAsync(
                    http,
                    AnthropicMessagesTranslator.ToStream(
                        lease.Worker.InferAsync(request, cancellationToken),
                        responseId,
                        modelName,
                        cancellationToken),
                    cancellationToken).ConfigureAwait(false);

                return;
            }

            var events = new List<InferenceEvent>();
            await foreach (var evt in lease.Worker.InferAsync(request, cancellationToken).ConfigureAwait(false))
            {
                events.Add(evt);
            }

            var (message, failure) = AnthropicMessagesTranslator.ToMessage(events, responseId, modelName);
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

        http.Items[ModelKey] = modelName;

        var located = await ModelLocator.LocateAsync(context.Store, modelName, cancellationToken)
            .ConfigureAwait(false);

        if (located is not { } model)
        {
            await WriteErrorAsync(
                http,
                InferenceErrorKind.ModelNotFound,
                $"'{modelName}' is not in the store. {ModelLocator.DescribeHowToGet(modelName)}")
                .ConfigureAwait(false);
            return;
        }

        if (await RefuseUnsupportedMediaAsync(request, model, runtime, cancellationToken)
            .ConfigureAwait(false) is { } unsupported)
        {
            await WriteErrorAsync(http, InferenceErrorKind.InvalidRequest, unsupported).ConfigureAwait(false);
            return;
        }

        ModelLease lease;
        try
        {
            lease = await scheduler
                .AcquireAsync(model.Id, model.Artifacts, new ModelLoadOptions(), cancellationToken)
                .ConfigureAwait(false);
        }
        catch (ModelLoadException failure)
        {
            await WriteErrorAsync(http, failure.Error).ConfigureAwait(false);
            return;
        }

        using (lease)
        {
            if (body.Stream)
            {
                await StreamAsync(
                    http,
                    ResponsesTranslator.ToStream(
                        lease.Worker.InferAsync(request, cancellationToken),
                        envelope,
                        cancellationToken),
                    cancellationToken).ConfigureAwait(false);

                return;
            }

            var events = new List<InferenceEvent>();
            await foreach (var evt in lease.Worker.InferAsync(request, cancellationToken).ConfigureAwait(false))
            {
                events.Add(evt);
            }

            var (response, failure) = ResponsesTranslator.ToResponse(events, envelope);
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
