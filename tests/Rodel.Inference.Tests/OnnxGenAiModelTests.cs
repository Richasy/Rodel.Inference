// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Runtime.Onnx;

namespace Rodel.Inference.Tests;

/// <summary>
/// Reading an ONNX Runtime GenAI model directory into static facts, without loading native code.
/// </summary>
[TestClass]
public sealed class OnnxGenAiModelTests
{
    private const string ValidConfig = """
        {
          "model": {
            "context_length": 4096,
            "type": "phi3",
            "vocab_size": 32064,
            "decoder": {
              "filename": "model.onnx",
              "head_size": 96,
              "hidden_size": 3072,
              "num_attention_heads": 32,
              "num_hidden_layers": 32,
              "num_key_value_heads": 32
            }
          },
          "search": { "max_length": 4096 }
        }
        """;

    [TestMethod]
    public void Read_BuildsModelInfoFromTheConfigGeometry()
    {
        using var model = new ModelFixture(ValidConfig, irVersion: 13);

        var descriptor = OnnxGenAiModelInspector.Read(model.Directory);
        var info = descriptor.Info;

        Assert.AreEqual("phi3", info.Architecture);
        Assert.AreEqual(4096, info.TrainedContextLength);
        Assert.AreEqual(32, info.BlockCount);
        Assert.AreEqual(3072, info.EmbeddingLength);
        Assert.AreEqual(32, info.HeadCountKv);
        Assert.AreEqual(96, info.KeyLength);
        Assert.AreEqual(96, info.ValueLength);
        Assert.AreEqual(32, info.AttentionLayerCount);

        // Key and value summed across every attention block, per token: 2 * 32 * 32 * 96.
        Assert.AreEqual(2UL * 32 * 32 * 96, info.KvElementsPerToken);

        // No sliding window and no recurrent state - the config declares neither.
        Assert.AreEqual(0UL, info.SwaKvElementsPerToken);
        Assert.AreEqual(0UL, info.RecurrentStateBytes);
    }

    [TestMethod]
    public void Read_ClaimsChatOnlyWhenATokenizerConfigDeclaresAChatTemplate()
    {
        // A model whose root carries a tokenizer_config.json with a non-empty chat_template is a chat
        // model; without it, only raw completion is claimed. A capability advertised and not served
        // is worse than one absent, and Chat cannot be honestly served without the template that
        // turns a conversation into the model's trained prompt.
        using (var withTemplate = new ModelFixture(ValidConfig, irVersion: 13, chatTemplate: "{{ messages }}"))
        {
            var info = OnnxGenAiModelInspector.Read(withTemplate.Directory).Info;
            Assert.AreEqual(ModelCapabilities.Chat | ModelCapabilities.Completion, info.Capabilities);
        }

        using var withoutTemplate = new ModelFixture(ValidConfig, irVersion: 13);
        var completionOnly = OnnxGenAiModelInspector.Read(withoutTemplate.Directory).Info;
        Assert.AreEqual(ModelCapabilities.Completion, completionOnly.Capabilities);
        Assert.IsFalse(completionOnly.Capabilities.HasFlag(ModelCapabilities.Chat));
    }

    [TestMethod]
    public void Read_UsesOnlyTheDirectoryRootForTheConfig()
    {
        // The directory the artifacts point at must itself be the model root. A genai_config.json in
        // a subdirectory must not be recursed into and adopted, because a parent holding several
        // model variants would then load an arbitrary one the caller never named.
        var root = Path.Combine(Path.GetTempPath(), "rin-onnx-nested-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(Path.Combine(root, "variant"));
        try
        {
            File.WriteAllText(Path.Combine(root, "variant", "genai_config.json"), ValidConfig);

            Assert.ThrowsExactly<FileNotFoundException>(() => OnnxGenAiModelInspector.Read(root));
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [TestMethod]
    public void Read_FailsExplicitlyWhenAModelFileCannotBeMeasured()
    {
        // A file whose size cannot be read must fail the inspection, never be silently omitted: a
        // missing file would under-count the footprint and let a model that does not fit be reported
        // as one that does. This is checkable where a file can be locked exclusively; skipped
        // elsewhere.
        if (!OperatingSystem.IsWindows())
        {
            Assert.Inconclusive("Exclusive file locking is asserted on Windows.");
            return;
        }

        using var model = new ModelFixture(ValidConfig, irVersion: 13);
        var weights = Path.Combine(model.Directory, "weights.bin");
        File.WriteAllBytes(weights, new byte[16]);

        using var exclusive = new FileStream(weights, FileMode.Open, FileAccess.Read, FileShare.None);

        Assert.ThrowsExactly<InvalidDataException>(() => OnnxGenAiModelInspector.Read(model.Directory));
    }

    [TestMethod]
    public void Read_DoesNotFabricateAQuantizationOrParameterCount()
    {
        using var model = new ModelFixture(ValidConfig, irVersion: 13);

        var info = OnnxGenAiModelInspector.Read(model.Directory).Info;

        // The config declares neither, and inventing either is a fact this backend cannot know.
        Assert.IsNull(info.Quantization);
        Assert.IsNull(info.ParameterCount);
    }

    [TestMethod]
    public void Read_ReadsTheDeclaredIrVersionFromTheDecoder()
    {
        using var model = new ModelFixture(ValidConfig, irVersion: 13);

        var descriptor = OnnxGenAiModelInspector.Read(model.Directory);

        // The IR version is read from the decoder file's first bytes, so a model declaring IR 13
        // against a runtime accepting only IR 11 is a mismatch that is knowable before a worker is
        // launched.
        Assert.AreEqual(13, descriptor.DeclaredIrVersion);
        Assert.IsTrue(descriptor.DeclaredIrVersion > OnnxIrCeiling.Measure(AcceptsUpTo(11)));
        Assert.IsFalse(descriptor.DeclaredIrVersion > OnnxIrCeiling.Measure(AcceptsUpTo(13)));
    }

    [TestMethod]
    public void Read_FailsClearlyWhenGeometryIsMissingRatherThanEstimatingZero()
    {
        const string noKvHeads = """
            {
              "model": {
                "context_length": 4096,
                "type": "phi3",
                "decoder": {
                  "filename": "model.onnx",
                  "head_size": 96,
                  "hidden_size": 3072,
                  "num_hidden_layers": 32
                }
              }
            }
            """;

        using var model = new ModelFixture(noKvHeads, irVersion: 13);

        var failure = Assert.ThrowsExactly<InvalidDataException>(() => OnnxGenAiModelInspector.Read(model.Directory));
        StringAssert.Contains(failure.Message, "num_key_value_heads", StringComparison.Ordinal);
    }

    [TestMethod]
    public void Read_FailsWhenThereIsNoConfig()
    {
        var directory = Path.Combine(Path.GetTempPath(), "rin-onnx-noconfig-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        try
        {
            Assert.ThrowsExactly<FileNotFoundException>(() => OnnxGenAiModelInspector.Read(directory));
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    [TestMethod]
    public void Read_FailsWhenTheDecoderFileIsAbsent()
    {
        var directory = Path.Combine(Path.GetTempPath(), "rin-onnx-nodecoder-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        try
        {
            File.WriteAllText(Path.Combine(directory, "genai_config.json"), ValidConfig);
            var failure = Assert.ThrowsExactly<InvalidDataException>(() => OnnxGenAiModelInspector.Read(directory));
            StringAssert.Contains(failure.Message, "model.onnx", StringComparison.Ordinal);
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    [TestMethod]
    public void EstimateMemory_IsAnIncompleteLowerBoundOfWeightsAndF16KvCache()
    {
        using var model = new ModelFixture(ValidConfig, irVersion: 13);

        var info = OnnxGenAiModelInspector.Read(model.Directory).Info;
        var runtime = new OnnxGenAiRuntime(
            new OnnxGenAiPayloadStore(Http(), Path.Combine(Path.GetTempPath(), "rin-onnxgenai-est")),
            new OnnxGenAiRuntimeOptions());

        var hardware = new HardwareProfile(
            [new DeviceInfo("CUDA0", "CUDA0", "cuda", 24UL * 1024 * 1024 * 1024, 20UL * 1024 * 1024 * 1024, false)],
            64UL * 1024 * 1024 * 1024,
            32UL * 1024 * 1024 * 1024,
            "win-x64-cuda12");

        var estimate = runtime.EstimateMemory(info, new ModelLoadOptions(), hardware);

        // KV cache at F16: KvElementsPerToken * context * 2.
        Assert.AreEqual(info.KvElementsPerToken * 4096UL * 2UL, estimate.KvCacheBytes);

        // The transient compute allocation is unknown until measured, so it is reported as zero and
        // the estimate is declared incomplete rather than padded with an invented coefficient.
        Assert.AreEqual(0UL, estimate.ComputeBufferBytes);
        Assert.IsFalse(estimate.IsComplete);

        // Weights are the on-disk bytes, and the total is exactly weights + KV cache - no padding and
        // no compute term.
        Assert.AreEqual(info.FileSizeBytes, estimate.WeightsBytes);
        Assert.AreEqual(estimate.WeightsBytes + estimate.KvCacheBytes, estimate.TotalBytes);

        // A device is reported, so the whole model is placed on it and nothing spills to the host.
        Assert.AreEqual(estimate.TotalBytes, estimate.DeviceBytes);
        Assert.AreEqual(0UL, estimate.HostBytes);
        Assert.AreEqual(info.BlockCount, estimate.GpuLayers);
    }

    private static Func<byte[], bool> AcceptsUpTo(int ceiling) => bytes => bytes[1] <= ceiling;

    private static HttpClient Http()
    {
        var http = new HttpClient();
        http.DefaultRequestHeaders.UserAgent.ParseAdd("rin-test");
        return http;
    }

    /// <summary>A temporary ONNX Runtime GenAI model directory: a config and a decoder file.</summary>
    private sealed class ModelFixture : IDisposable
    {
        public ModelFixture(string config, int irVersion, string? chatTemplate = null)
        {
            Directory = Path.Combine(Path.GetTempPath(), "rin-onnx-model-" + Guid.NewGuid().ToString("N"));
            System.IO.Directory.CreateDirectory(Directory);
            File.WriteAllText(Path.Combine(Directory, "genai_config.json"), config);

            if (chatTemplate is not null)
            {
                File.WriteAllText(
                    Path.Combine(Directory, "tokenizer_config.json"),
                    $$"""{"chat_template": {{System.Text.Json.JsonSerializer.Serialize(chatTemplate)}}}""");
            }

            // A minimal ModelProto: field 1 (ir_version) as a single-byte varint, then filler so the
            // file has a measurable size for the weights estimate.
            var decoder = new byte[512];
            decoder[0] = 0x08;
            decoder[1] = (byte)irVersion;
            File.WriteAllBytes(Path.Combine(Directory, "model.onnx"), decoder);
        }

        public string Directory { get; }

        public void Dispose() => System.IO.Directory.Delete(Directory, recursive: true);
    }
}
