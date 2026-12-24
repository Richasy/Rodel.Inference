// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Microsoft.Extensions.AI;
using Rodel.Inference.Core;
using System.Security.Cryptography;

namespace Rodel.Inference.Tests;

/// <summary>Protects local artifact identity and source preservation; synthetic bytes do not establish GGUF compatibility.</summary>
[TestClass]
public sealed class LocalModelFilesTests
{
    /// <summary>
    /// Replacing weights at the same path must change scheduler identity, while binding must neither import nor rewrite the source.
    /// Content hashes, rather than a filename or timestamp, distinguish weights and projector revisions so incompatible artifacts cannot reuse one worker.
    /// </summary>
    [TestMethod]
    public async Task ReplacedLocalFile_ResolvesNewContentIdentity_WithoutChangingSource()
    {
        var root = Path.Combine(Path.GetTempPath(), "Rodel.Inference.Tests", Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        try
        {
            var file = Path.Combine(root, "local model.gguf");
            byte[] original = [1, 2, 3];
            await File.WriteAllBytesAsync(file, original, TestContext.CancellationToken);
            var first = await LocalModelFiles.ResolveAsync(new ModelArtifacts(file), TestContext.CancellationToken);
            Assert.AreEqual(file, first.Artifacts.ModelPath);
            Assert.AreEqual("sha256:" + Convert.ToHexString(SHA256.HashData(original)).ToLowerInvariant(), first.Id.Digest);
            CollectionAssert.AreEqual(original, await File.ReadAllBytesAsync(file, TestContext.CancellationToken));
            await File.WriteAllBytesAsync(file, [4, 5, 6], TestContext.CancellationToken);
            var changed = await LocalModelFiles.ResolveAsync(new ModelArtifacts(file), TestContext.CancellationToken);
            Assert.AreNotEqual(first.Id.Digest, changed.Id.Digest);
            Assert.HasCount(1, Directory.GetFiles(root));
            var projector = Path.Combine(root, "projector.gguf");
            await File.WriteAllBytesAsync(projector, [7, 8], TestContext.CancellationToken);
            var withProjector = await LocalModelFiles.ResolveAsync(new ModelArtifacts(file, projector), TestContext.CancellationToken);
            await File.WriteAllBytesAsync(projector, [9, 10], TestContext.CancellationToken);
            var changedProjector = await LocalModelFiles.ResolveAsync(new ModelArtifacts(file, projector), TestContext.CancellationToken);
            Assert.AreNotEqual(withProjector.Id.Digest, changedProjector.Id.Digest);
            Assert.AreEqual(projector, changedProjector.Artifacts.ProjectorPath);
            Assert.HasCount(2, Directory.GetFiles(root));
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    /// <summary>Missing selected weights must report an actionable model error, never fall back to downloading or another model.</summary>
    [TestMethod]
    public async Task MissingLocalFile_ReportsModelNotFound()
    {
        var file = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N"), "missing.gguf");
        var failure = await Assert.ThrowsAsync<ModelLoadException>(async () =>
            await LocalModelFiles.ResolveAsync(new ModelArtifacts(file), TestContext.CancellationToken));
        Assert.AreEqual(InferenceErrorKind.ModelNotFound, failure.Error.Kind);
        Assert.IsFalse(Directory.Exists(Path.GetDirectoryName(file)));
    }

    /// <summary>
    /// Middleware may copy the published model path into ChatOptions.ModelId. It must still route to the bound artifact identity,
    /// not reinterpret that display path as an unregistered store model, while response metadata continues reporting the caller's path.
    /// </summary>
    [TestMethod]
    public async Task LocalFileClient_DisplayModelOverride_RetainsBoundRoutingIdentity()
    {
        const string key = "file:bound-artifact-identity";
        const string path = @"C:\models\local model.gguf";
        var session = new ScriptedSession(new InferenceEvent.Completed(InferenceFinishReason.Stop, null));
        using var client = new InferenceChatClient(session, key, path);
        await foreach (var update in client.GetStreamingResponseAsync(
            [new Microsoft.Extensions.AI.ChatMessage(Microsoft.Extensions.AI.ChatRole.User, "hello")],
            new ChatOptions { ModelId = path }, TestContext.CancellationToken))
        {
            Assert.AreEqual(path, update.ModelId);
        }

        CollectionAssert.AreEqual(new[] { key }, session.Requested);
    }

    /// <summary>
    /// An explicit context budget must reach worker acquisition rather than silently reverting to the model's trained context.
    /// A second client with another budget must not inherit the first binding. The existing worker fake stops at inference, after recording real scheduling.
    /// </summary>
    [TestMethod]
    public async Task BoundContextOptions_ReachWorkerAcquisition_AndRemainClientSpecific()
    {
        var root = Path.Combine(Path.GetTempPath(), "rin-load-binding-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        try
        {
            var file = Path.Combine(root, "weights.gguf");
            await File.WriteAllBytesAsync(file, [1, 2, 3], TestContext.CancellationToken);
            var runtime = new ScriptedRuntime();
            runtime.Register(file, SchedulerFixtures.Model(1024));
            await using var session = new EmbeddedSession(new HttpClient(), new ModelStore(Path.Combine(root, "store")),
                new ModelScheduler(runtime));
            foreach (var context in new[] { 16384, 8192 })
            {
                var key = await session.RegisterLocalModelAsync(new ModelArtifacts(file),
                    new ModelLoadOptions { ContextLength = context }, TestContext.CancellationToken);
                await using var stream = session.InferAsync(key, new InferenceRequest([]), TestContext.CancellationToken).GetAsyncEnumerator();
                await Assert.ThrowsAsync<NotSupportedException>(async () => await stream.MoveNextAsync());
                Assert.AreEqual(context, runtime.Attempts[^1].ContextLength);
            }

            Assert.HasCount(2, runtime.Attempts);
        }
        finally { Directory.Delete(root, recursive: true); }
    }

    [TestMethod]
    public async Task LocalSplitWithProjector_MatchesStoredManifestCompositeDigest()
    {
        var root = Path.Combine(Path.GetTempPath(), "rin-local-identity-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        try
        {
            byte[] shard1Bytes = [10, 20, 30];
            byte[] shard2Bytes = [40, 50, 60];
            byte[] projectorBytes = [70, 80];

            var shard1Path = Path.Combine(root, "qwen-Q4_K_M-00001-of-00002.gguf");
            var shard2Path = Path.Combine(root, "qwen-Q4_K_M-00002-of-00002.gguf");
            var projectorPath = Path.Combine(root, "mmproj-F16.gguf");
            await File.WriteAllBytesAsync(shard1Path, shard1Bytes, TestContext.CancellationToken);
            await File.WriteAllBytesAsync(shard2Path, shard2Bytes, TestContext.CancellationToken);
            await File.WriteAllBytesAsync(projectorPath, projectorBytes, TestContext.CancellationToken);

            var local = await LocalModelFiles.ResolveAsync(
                new ModelArtifacts(shard1Path, projectorPath),
                TestContext.CancellationToken);

            var manifest = new ModelManifest
            {
                Source = ModelSourceId.HuggingFace,
                Repository = "owner/qwen-GGUF",
                Revision = "rev1",
                PulledAt = DateTimeOffset.UnixEpoch,
                Layers =
                [
                    new ModelLayer(ModelLayerRole.Model, "Q4_K_M/qwen-Q4_K_M-00001-of-00002.gguf", "sha256:" + Convert.ToHexStringLower(SHA256.HashData(shard1Bytes)), shard1Bytes.Length),
                    new ModelLayer(ModelLayerRole.Model, "Q4_K_M/qwen-Q4_K_M-00002-of-00002.gguf", "sha256:" + Convert.ToHexStringLower(SHA256.HashData(shard2Bytes)), shard2Bytes.Length),
                    new ModelLayer(ModelLayerRole.Projector, "mmproj-F16.gguf", "sha256:" + Convert.ToHexStringLower(SHA256.HashData(projectorBytes)), projectorBytes.Length),
                ],
            };

            Assert.AreEqual(manifest.ModelDigest, local.Id.Digest);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    /// <summary>Gets or sets the cancellation boundary for owned temporary artifact reads.</summary>
    public TestContext TestContext { get; set; } = null!;
}
