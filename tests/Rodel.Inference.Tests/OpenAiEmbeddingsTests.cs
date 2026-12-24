// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Runtime.LlamaCpp;
using Rodel.Inference.Server;
using System.Buffers.Binary;
using System.IO.Pipelines;
using System.Text;
using System.Text.Json;

namespace Rodel.Inference.Tests;

/// <summary>
/// Pins the embeddings wire shape, and the encoding a .NET client actually asks for.
/// </summary>
[TestClass]
public sealed class OpenAiEmbeddingsTests
{
    private const string Model = "bge-m3";

    private static EmbeddingsRequestDto Request(string json)
        => JsonSerializer.Deserialize(json, EmbeddingsJson.Request)!;

    private static EmbeddingResult Result(params float[][] vectors)
        => new([.. vectors.Select(vector => new ReadOnlyMemory<float>(vector))], new InferenceUsage(7, 0));

    // ---- Reading requests --------------------------------------------------------------------

    [TestMethod]
    public void Read_AcceptsASingleString()
    {
        var (request, format, rejection) = OpenAiEmbeddingsTranslator.Read(
            Request("""{"model":"bge-m3","input":"hello"}"""));

        Assert.IsNull(rejection);
        CollectionAssert.AreEqual(new[] { "hello" }, request!.Inputs.ToArray());
        Assert.AreEqual(OpenAiEmbeddingsTranslator.Encoding.Float, format);
    }

    [TestMethod]
    public void Read_AcceptsABatch()
    {
        // Embedding a corpus one round trip at a time is the difference between indexing in
        // seconds and in minutes, and every client sends batches.
        var (request, _, _) = OpenAiEmbeddingsTranslator.Read(
            Request("""{"model":"bge-m3","input":["a","bb","ccc"]}"""));

        CollectionAssert.AreEqual(new[] { "a", "bb", "ccc" }, request!.Inputs.ToArray());
    }

    [TestMethod]
    public void Read_DefaultsToFloatEncoding()
    {
        var (_, format, _) = OpenAiEmbeddingsTranslator.Read(
            Request("""{"model":"bge-m3","input":"x"}"""));

        Assert.AreEqual(OpenAiEmbeddingsTranslator.Encoding.Float, format);
    }

    [TestMethod]
    public void Read_AcceptsBase64Encoding()
    {
        var (_, format, rejection) = OpenAiEmbeddingsTranslator.Read(
            Request("""{"model":"bge-m3","input":"x","encoding_format":"base64"}"""));

        Assert.IsNull(rejection);
        Assert.AreEqual(OpenAiEmbeddingsTranslator.Encoding.Base64, format);
    }

    [TestMethod]
    public void Read_RefusesAnUnknownEncoding()
    {
        var (_, _, rejection) = OpenAiEmbeddingsTranslator.Read(
            Request("""{"model":"bge-m3","input":"x","encoding_format":"protobuf"}"""));

        StringAssert.Contains(rejection!, "encoding_format");
    }

    [TestMethod]
    public void Read_RefusesTokenArrayInput()
    {
        // Part of the specification and not supported here. Refusing beats embedding something
        // that is not what the caller meant.
        var (_, _, rejection) = OpenAiEmbeddingsTranslator.Read(
            Request("""{"model":"bge-m3","input":[[1,2,3]]}"""));

        StringAssert.Contains(rejection!, "input");
    }

    [TestMethod]
    public void Read_RefusesAnEmptyBatch()
    {
        var (_, _, rejection) = OpenAiEmbeddingsTranslator.Read(
            Request("""{"model":"bge-m3","input":[]}"""));

        StringAssert.Contains(rejection!, "empty");
    }

    // ---- Writing responses -------------------------------------------------------------------

    [TestMethod]
    public void Write_ReturnsNumbersWhenFloatWasAskedFor()
    {
        var response = OpenAiEmbeddingsTranslator.Write(
            Result([0.5f, -0.25f]),
            Model,
            OpenAiEmbeddingsTranslator.Encoding.Float);

        Assert.AreEqual("list", response.Object);
        Assert.AreEqual(Model, response.Model);

        using var document = JsonDocument.Parse(JsonSerializer.Serialize(response, EmbeddingsJson.Response));
        var embedding = document.RootElement.GetProperty("data")[0].GetProperty("embedding");
        Assert.AreEqual(JsonValueKind.Array, embedding.ValueKind);
        Assert.AreEqual(0.5f, embedding[0].GetSingle());
        Assert.AreEqual(-0.25f, embedding[1].GetSingle());
    }

    [TestMethod]
    public void Write_ReturnsLittleEndianFloat32Base64WhenAskedFor()
    {
        // The official OpenAI .NET package sets encoding_format = base64 on every embedding
        // request, in all three of its input overloads, and older releases threw outright on an
        // array of numbers - ollama#6934. For a .NET-first project this is mandatory, not optional.
        var response = OpenAiEmbeddingsTranslator.Write(
            Result([1.0f, -2.0f, 0.5f]),
            Model,
            OpenAiEmbeddingsTranslator.Encoding.Base64);

        using var document = JsonDocument.Parse(JsonSerializer.Serialize(response, EmbeddingsJson.Response));
        var embedding = document.RootElement.GetProperty("data")[0].GetProperty("embedding");
        Assert.AreEqual(JsonValueKind.String, embedding.ValueKind);

        var bytes = Convert.FromBase64String(embedding.GetString()!);
        Assert.HasCount(12, bytes);
        Assert.AreEqual(1.0f, BinaryPrimitives.ReadSingleLittleEndian(bytes.AsSpan(0)));
        Assert.AreEqual(-2.0f, BinaryPrimitives.ReadSingleLittleEndian(bytes.AsSpan(4)));
        Assert.AreEqual(0.5f, BinaryPrimitives.ReadSingleLittleEndian(bytes.AsSpan(8)));
    }

    [TestMethod]
    public void Write_NumbersEachVectorByItsPositionInTheBatch()
    {
        var response = OpenAiEmbeddingsTranslator.Write(
            Result([1f], [2f], [3f]),
            Model,
            OpenAiEmbeddingsTranslator.Encoding.Float);

        CollectionAssert.AreEqual(
            new[] { 0, 1, 2 },
            response.Data.Select(item => item.Index).ToArray());
    }

    [TestMethod]
    public void Write_ReportsPromptTokensAsTheTotal()
    {
        // There are no completion tokens in an embedding, so total equals prompt. Reporting zero
        // would make a client's cost accounting silently wrong.
        var response = OpenAiEmbeddingsTranslator.Write(
            Result([1f]),
            Model,
            OpenAiEmbeddingsTranslator.Encoding.Float);

        Assert.AreEqual(7, response.Usage.PromptTokens);
        Assert.AreEqual(7, response.Usage.TotalTokens);
    }

    [TestMethod]
    [DataRow(false)]
    [DataRow(true)]
    public async Task WriteResponseAsync_MatchesDtoSerializationByteForByteWithoutRoundTrips(
        bool useBase64)
    {
        var format = useBase64
            ? OpenAiEmbeddingsTranslator.Encoding.Base64
            : OpenAiEmbeddingsTranslator.Encoding.Float;
        var v1 = new float[256];
        var v2 = new float[256];
        for (var i = 0; i < v1.Length; i++)
        {
            v1[i] = (i - 128) * 0.25f;
            v2[i] = (128 - i) * 0.125f;
        }

        var result = Result(v1, v2);
        var dtoBytes = JsonSerializer.SerializeToUtf8Bytes(
            OpenAiEmbeddingsTranslator.Write(result, Model, format),
            EmbeddingsJson.Response);

        using var ms = new MemoryStream();
        var pipeWriter = PipeWriter.Create(ms, new StreamPipeWriterOptions(leaveOpen: true));
        await OpenAiEmbeddingsTranslator.WriteResponseAsync(
            pipeWriter,
            result,
            Model,
            format,
            CancellationToken.None).ConfigureAwait(false);
        await pipeWriter.CompleteAsync().ConfigureAwait(false);

        Assert.AreEqual(Encoding.UTF8.GetString(dtoBytes), Encoding.UTF8.GetString(ms.ToArray()));
    }

    // ---- Worker configuration ----------------------------------------------------------------

    [TestMethod]
    public void Build_PassesTheEmbeddingsFlagOnlyForAnEmbeddingWorker()
    {
        // The flag restricts the process to the embedding endpoints, so passing it to a chat worker
        // would break chat and omitting it from an embedding worker makes /v1/embeddings answer
        // 400 with "This server does not support embeddings".
        var generate = LlamaServerArguments.Build("m.gguf", 1, "k", new ModelLoadOptions());
        var embed = LlamaServerArguments.Build(
            "m.gguf",
            1,
            "k",
            new ModelLoadOptions { Purpose = WorkerPurpose.Embed });

        Assert.DoesNotContain("--embeddings", generate);
        Assert.Contains("--embeddings", embed);
    }

    [TestMethod]
    public void CanReuse_RefusesToServeEmbeddingsFromAChatWorker()
    {
        // Two purposes for one model are two residents. A worker launched to generate text cannot
        // answer /v1/embeddings at all, so reusing it would fail at the request rather than load a
        // second worker.
        Assert.IsFalse(Core.SchedulerPolicy.CanReuse(
            new ModelLoadOptions { Purpose = WorkerPurpose.Generate },
            new ModelLoadOptions { Purpose = WorkerPurpose.Embed },
            out var reason));

        StringAssert.Contains(reason, "purpose");
    }

    // ---- Error reporting ---------------------------------------------------------------------

    [TestMethod]
    public void Envelope_CarriesTheWorkersOwnExplanation()
    {
        // Dropping the detail leaves a caller with "Worker returned 500" when the worker said
        // exactly what was wrong, which is what asking an embedding model to chat produces.
        var envelope = OpenAiError.Envelope(new InferenceError(
            InferenceErrorKind.Internal,
            "Worker returned 500.",
            "the model has no chat template"));

        StringAssert.Contains(envelope.Error.Message, "Worker returned 500.");
        StringAssert.Contains(envelope.Error.Message, "no chat template");
    }

    [TestMethod]
    public void Envelope_BoundsAnOversizedDetail()
    {
        // A worker's detail can be a log; an error body is not a place to put one.
        var envelope = OpenAiError.Envelope(new InferenceError(
            InferenceErrorKind.Internal,
            "failed.",
            new string('x', 5000)));

        Assert.IsLessThan(600, envelope.Error.Message.Length);
        Assert.EndsWith("...", envelope.Error.Message);
    }

    [TestMethod]
    public void Envelope_LeavesTheMessageAloneWhenThereIsNoDetail()
    {
        var envelope = OpenAiError.Envelope(new InferenceError(InferenceErrorKind.ModelNotFound, "gone."));

        Assert.AreEqual("gone.", envelope.Error.Message);
        Assert.AreEqual("not_found_error", envelope.Error.Type);
    }
}
