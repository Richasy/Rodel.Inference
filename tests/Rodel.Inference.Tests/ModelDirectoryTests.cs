// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;
using System.Runtime.InteropServices;

namespace Rodel.Inference.Tests;

/// <summary>
/// An ONNX Runtime GenAI model is presented as a directory laid out under each file's exact relative
/// path, from content-addressed blobs. The counterpart to <see cref="SplitModelTests"/> for a tree
/// of files rather than a flat set of shards.
/// </summary>
[TestClass]
public sealed class ModelDirectoryTests
{
    private static string Digest(char fill) => "sha256:" + new string(fill, 64);

    private static ModelManifest Manifest(string root, params ModelLayer[] layers) => new()
    {
        Source = ModelSourceId.HuggingFace,
        Repository = "microsoft/Phi-3-mini-4k-instruct-onnx",
        Revision = "abc123",
        PulledAt = DateTimeOffset.UnixEpoch,
        Format = ModelArtifactFormat.OnnxGenAiDirectory,
        OnnxRoot = root,
        Layers = layers,
    };

    private static ModelManifest StandardManifest() => Manifest(
        "cuda/cuda-int4-rtn-block-32",
        new ModelLayer(ModelLayerRole.Model, "cuda/cuda-int4-rtn-block-32/genai_config.json", Digest('a'), 10),
        new ModelLayer(ModelLayerRole.Model, "cuda/cuda-int4-rtn-block-32/model.onnx", Digest('b'), 20),
        new ModelLayer(ModelLayerRole.Model, "cuda/cuda-int4-rtn-block-32/model.onnx.data", Digest('c'), 30),
        new ModelLayer(ModelLayerRole.Model, "cuda/cuda-int4-rtn-block-32/tokenizer.json", Digest('d'), 40));

    private static string TempRoot()
    {
        var path = Path.Combine(Path.GetTempPath(), "rin-directory-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(path);
        return path;
    }

    private static void WriteBlob(ModelStore store, string digest, long size)
    {
        Directory.CreateDirectory(store.Layout.BlobsPath);
        ModelStoreLayout.TryNormalizeDigest(digest, out var normalized);
        File.WriteAllBytes(Path.Combine(store.Layout.BlobsPath, normalized), new byte[size]);
    }

    private static void WriteEveryBlob(ModelStore store, ModelManifest manifest)
    {
        foreach (var layer in manifest.Layers)
        {
            WriteBlob(store, layer.Digest, layer.SizeBytes);
        }
    }

    [TestMethod]
    public void Materialize_LaysEachFileOutUnderItsRelativePath()
    {
        var root = TempRoot();
        var store = new ModelStore(root);
        var manifest = StandardManifest();
        WriteEveryBlob(store, manifest);

        ModelDirectory.Materialize(store.Layout, store.Blobs, manifest);

        var directory = ModelDirectory.GetDirectory(store.Layout, manifest);
        StringAssert.StartsWith(directory, store.Layout.OnnxPath, StringComparison.OrdinalIgnoreCase);

        // genai_config.json lands at the presented root, not under the repository prefix.
        Assert.IsTrue(File.Exists(Path.Combine(directory, "genai_config.json")));
        Assert.IsTrue(File.Exists(Path.Combine(directory, "model.onnx")));
        Assert.IsTrue(File.Exists(Path.Combine(directory, "model.onnx.data")));
        Assert.IsTrue(File.Exists(Path.Combine(directory, "tokenizer.json")));

        Directory.Delete(root, recursive: true);
    }

    [TestMethod]
    public void Materialize_PreservesNestedSubdirectories()
    {
        var root = TempRoot();
        try
        {
            var store = new ModelStore(root);
            var manifest = Manifest(
                "onnx",
                new ModelLayer(ModelLayerRole.Model, "onnx/genai_config.json", Digest('a'), 10),
                new ModelLayer(ModelLayerRole.Model, "onnx/weights/nested/model.onnx.data", Digest('b'), 20));
            WriteEveryBlob(store, manifest);

            ModelDirectory.Materialize(store.Layout, store.Blobs, manifest);
            var directory = ModelDirectory.GetDirectory(store.Layout, manifest);

            var nested = Path.Combine(directory, "weights", "nested", "model.onnx.data");
            Assert.IsTrue(File.Exists(nested));
            Assert.AreEqual(20, new FileInfo(nested).Length);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [TestMethod]
    public void Materialize_UsesLinksNotCopiesOnNtfs()
    {
        var root = TempRoot();
        try
        {
            var store = new ModelStore(root);
            var manifest = StandardManifest();
            WriteEveryBlob(store, manifest);

            var results = ModelDirectory.Materialize(store.Layout, store.Blobs, manifest);

            if (SupportsHardLinks(root))
            {
                Assert.IsTrue(results.All(r => r == ModelDirectory.Presentation.Linked));
            }
            else
            {
                Assert.IsTrue(results.All(r => r == ModelDirectory.Presentation.Copied));
            }
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [TestMethod]
    public void Materialize_FallsBackToCopyingWhenHardLinksAreUnavailable()
    {
        var root = TempRoot();
        try
        {
            var store = new ModelStore(root);
            var manifest = StandardManifest();
            WriteEveryBlob(store, manifest);

            var first = ArtifactMaterializer.MaterializeDirectory(
                store.Layout,
                store.Blobs,
                manifest,
                tryLink: static (_, _) => false);
            Assert.IsTrue(first.All(r => r == MaterializedPresentation.Copied));

            var directory = ModelDirectory.GetDirectory(store.Layout, manifest);
            Assert.AreEqual(20, new FileInfo(Path.Combine(directory, "model.onnx")).Length);

            var second = ArtifactMaterializer.MaterializeDirectory(
                store.Layout,
                store.Blobs,
                manifest,
                tryLink: static (_, _) => false);
            Assert.IsTrue(second.All(r => r == MaterializedPresentation.AlreadyPresent));
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    private static bool SupportsHardLinks(string path)
    {
        if (!OperatingSystem.IsWindows())
        {
            return false;
        }

        var rootPath = Path.GetPathRoot(Path.GetFullPath(path));
        if (string.IsNullOrEmpty(rootPath))
        {
            return false;
        }

        var format = new DriveInfo(rootPath).DriveFormat;
        return string.Equals(format, "NTFS", StringComparison.OrdinalIgnoreCase)
            || string.Equals(format, "ReFS", StringComparison.OrdinalIgnoreCase);
    }

    [TestMethod]
    public void Materialize_IsIdempotent()
    {
        var root = TempRoot();
        var store = new ModelStore(root);
        var manifest = StandardManifest();
        WriteEveryBlob(store, manifest);

        ModelDirectory.Materialize(store.Layout, store.Blobs, manifest);
        var second = ModelDirectory.Materialize(store.Layout, store.Blobs, manifest);

        Assert.IsTrue(second.All(r => r == ModelDirectory.Presentation.AlreadyPresent));

        Directory.Delete(root, recursive: true);
    }

    [TestMethod]
    public void Identity_IsDerivedFromTheWholeFileSetNotTheConfig()
    {
        // Two variants with an identical genai_config.json but different weights must not collide.
        var a = Manifest(
            "v",
            new ModelLayer(ModelLayerRole.Model, "v/genai_config.json", Digest('a'), 10),
            new ModelLayer(ModelLayerRole.Model, "v/model.onnx", Digest('b'), 20));
        var b = Manifest(
            "v",
            new ModelLayer(ModelLayerRole.Model, "v/genai_config.json", Digest('a'), 10),
            new ModelLayer(ModelLayerRole.Model, "v/model.onnx", Digest('c'), 20));

        Assert.AreNotEqual(ModelDirectory.ComputeIdentity(a), ModelDirectory.ComputeIdentity(b));
    }

    [TestMethod]
    public void Identity_IsStableRegardlessOfLayerOrder()
    {
        var forward = Manifest(
            "v",
            new ModelLayer(ModelLayerRole.Model, "v/a", Digest('a'), 10),
            new ModelLayer(ModelLayerRole.Model, "v/b", Digest('b'), 20));
        var reversed = Manifest(
            "v",
            new ModelLayer(ModelLayerRole.Model, "v/b", Digest('b'), 20),
            new ModelLayer(ModelLayerRole.Model, "v/a", Digest('a'), 10));

        Assert.AreEqual(ModelDirectory.ComputeIdentity(forward), ModelDirectory.ComputeIdentity(reversed));
    }

    [TestMethod]
    public void Materialize_RejectsTraversalDriveAndRootedPaths()
    {
        // A relative path comes from a remote registry, so it is validated before anything touches
        // disk. Each unsafe shape is refused where Materialize resolves it.
        foreach (var (root, path) in new[]
        {
            ("v", "v/../escape/x.onnx"),
            ("v", "v/sub/../../escape/x.onnx"),
            (string.Empty, "C:/windows/system32/x.onnx"),
            (string.Empty, "/etc/passwd"),
            ("v", "v/a//b.onnx"),
        })
        {
            var root2 = TempRoot();
            var store = new ModelStore(root2);
            var manifest = Manifest(root, new ModelLayer(ModelLayerRole.Model, path, Digest('a'), 10));

            Assert.ThrowsExactly<ArgumentException>(
                () => ModelDirectory.Materialize(store.Layout, store.Blobs, manifest),
                $"path '{path}' under root '{root}' should be refused");

            Directory.Delete(root2, recursive: true);
        }
    }

    [TestMethod]
    public void Identity_DistinguishesFormatAndDirectoryMetadata()
    {
        var onnx = Manifest(
            "v",
            new ModelLayer(ModelLayerRole.Model, "v/config.json", Digest('a'), 10),
            new ModelLayer(ModelLayerRole.Model, "v/weights.bin", Digest('b'), 20));
        var audioQwen = onnx with
        {
            Format = ModelArtifactFormat.AudioCppDirectory,
            DirectoryRoot = "v",
            OnnxRoot = null,
            RuntimeFamily = "qwen3_tts",
        };
        var audioIndex = audioQwen with { RuntimeFamily = "index_tts2" };

        Assert.AreNotEqual(ModelDirectory.ComputeIdentity(onnx), ModelDirectory.ComputeIdentity(audioQwen));
        Assert.AreNotEqual(ModelDirectory.ComputeIdentity(audioQwen), ModelDirectory.ComputeIdentity(audioIndex));
    }

    [TestMethod]
    public async Task LocateAsync_UsesVerifiedLegacyPresentationWithoutWriting()
    {
        var root = TempRoot();
        try
        {
            var store = new ModelStore(root);
            var manifest = StandardManifest();
            var reference = ModelReference.Parse("hf:microsoft/Phi-3-mini-4k-instruct-onnx:cuda-int4-rtn-block-32");
            WriteEveryBlob(store, manifest);
            await store.WriteAsync(reference, manifest);

            var legacyDir = ModelDirectory.GetLegacyDirectory(store.Layout, manifest);
            var canonicalDir = ModelDirectory.GetDirectory(store.Layout, manifest);
            Assert.AreNotEqual(legacyDir, canonicalDir);

            Directory.CreateDirectory(legacyDir);
            foreach (var layer in manifest.Layers)
            {
                var rel = ModelDirectory.RelativePath(manifest.PresentationRoot, layer.Path);
                File.Copy(store.Blobs.GetPath(layer.Digest), Path.Combine(legacyDir, rel));
            }

            var located = await ModelLocator.LocateAsync(store, reference.ToString());

            Assert.IsNotNull(located);
            Assert.AreEqual(legacyDir, located.Value.Artifacts.ModelPath);
            Assert.IsFalse(Directory.Exists(canonicalDir), "verified legacy presentation should not trigger rematerialization");
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [TestMethod]
    public async Task LocateAsync_RematerializesMissingPresentationFromExistingBlobs()
    {
        var root = TempRoot();
        try
        {
            var store = new ModelStore(root);
            var manifest = StandardManifest();
            var reference = ModelReference.Parse("hf:microsoft/Phi-3-mini-4k-instruct-onnx:cuda-int4-rtn-block-32");
            WriteEveryBlob(store, manifest);
            await store.WriteAsync(reference, manifest);

            var canonicalDir = ModelDirectory.GetDirectory(store.Layout, manifest);
            Assert.IsFalse(Directory.Exists(canonicalDir));

            var located = await ModelLocator.LocateAsync(store, reference.ToString());

            Assert.IsNotNull(located);
            Assert.AreEqual(canonicalDir, located.Value.Artifacts.ModelPath);
            Assert.IsTrue(File.Exists(Path.Combine(canonicalDir, "genai_config.json")));
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [TestMethod]
    public async Task LocateAsync_ThrowsActionableErrorWhenRematerializationCannotWrite()
    {
        var root = TempRoot();
        try
        {
            var store = new ModelStore(root);
            var manifest = StandardManifest();
            var reference = ModelReference.Parse("hf:microsoft/Phi-3-mini-4k-instruct-onnx:cuda-int4-rtn-block-32");
            WriteEveryBlob(store, manifest);
            await store.WriteAsync(reference, manifest);

            // Occupy the onnx presentation parent path with a regular file so directory creation fails
            // deterministically without mutating OS ACLs.
            await File.WriteAllTextAsync(store.Layout.OnnxPath, "read-only-blocker");

            var error = await Assert.ThrowsExactlyAsync<ModelLoadException>(async () =>
                await ModelLocator.LocateAsync(store, reference.ToString()));

            Assert.AreEqual(InferenceErrorKind.ModelLoadFailed, error.Error.Kind);
            StringAssert.Contains(error.Message, "rin pull");
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [TestMethod]
    public async Task LocateAsync_CanonicalizesOmittedAndExplicitLatestWhilePreservingDisplaySpelling()
    {
        var root = TempRoot();
        try
        {
            var store = new ModelStore(root);
            var manifest = new ModelManifest
            {
                Source = ModelSourceId.HuggingFace,
                Repository = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
                Revision = "abc123",
                PulledAt = DateTimeOffset.UnixEpoch,
                Format = ModelArtifactFormat.AudioCppDirectory,
                RuntimeFamily = "qwen3_tts",
                Layers =
                [
                    new ModelLayer(ModelLayerRole.Model, "config.json", Digest('a'), 10),
                ],
            };
            WriteEveryBlob(store, manifest);
            await store.CommitAsync(ModelReference.Parse("hf:Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"), manifest);

            var omitted = await ModelLocator.LocateAsync(store, "hf:Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice");
            var explicitLatest = await ModelLocator.LocateAsync(store, "hf:Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice:latest");

            Assert.IsNotNull(omitted);
            Assert.IsNotNull(explicitLatest);
            Assert.AreEqual(explicitLatest.Value.Id, omitted.Value.Id);
            Assert.AreEqual("hf:Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice:latest", omitted.Value.Id.Name);
            Assert.AreEqual("hf:Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", omitted.Value.DisplayName);
            Assert.AreEqual("hf:Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice:latest", explicitLatest.Value.DisplayName);
            Assert.AreEqual("hf:Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", new InferenceTarget(omitted.Value, null).Name);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [TestMethod]
    public async Task RemoveAsync_TakesThePresentedDirectoryWithIt()
    {
        var root = TempRoot();
        var store = new ModelStore(root);
        var manifest = StandardManifest();
        var reference = ModelReference.Parse("hf:microsoft/Phi-3-mini-4k-instruct-onnx:cuda-int4-rtn-block-32");
        WriteEveryBlob(store, manifest);

        ModelDirectory.Materialize(store.Layout, store.Blobs, manifest);
        await store.WriteAsync(reference, manifest);

        var directory = ModelDirectory.GetDirectory(store.Layout, manifest);
        Assert.IsTrue(Directory.Exists(directory));

        await store.RemoveAsync(reference);

        Assert.IsFalse(Directory.Exists(directory));

        Directory.Delete(root, recursive: true);
    }

    [TestMethod]
    public async Task RemoveAsync_KeepsADirectoryAnotherManifestStillPresents()
    {
        var root = TempRoot();
        var store = new ModelStore(root);
        var manifest = StandardManifest();
        WriteEveryBlob(store, manifest);

        ModelDirectory.Materialize(store.Layout, store.Blobs, manifest);
        await store.WriteAsync(ModelReference.Parse("hf:microsoft/Phi-3-mini-4k-instruct-onnx:cuda-int4-rtn-block-32"), manifest);
        await store.WriteAsync(ModelReference.Parse("hf:someone/mirror:cuda-int4-rtn-block-32"), manifest);

        await store.RemoveAsync(ModelReference.Parse("hf:microsoft/Phi-3-mini-4k-instruct-onnx:cuda-int4-rtn-block-32"));

        Assert.IsTrue(Directory.Exists(ModelDirectory.GetDirectory(store.Layout, manifest)),
            "the second name presents the same file set");

        Directory.Delete(root, recursive: true);
    }

    [TestMethod]
    public async Task LocateAsync_HandsBackTheOnnxDirectoryAsTheModelPath()
    {
        var root = TempRoot();
        var store = new ModelStore(root);
        var manifest = StandardManifest();
        var reference = ModelReference.Parse("hf:microsoft/Phi-3-mini-4k-instruct-onnx:cuda-int4-rtn-block-32");
        WriteEveryBlob(store, manifest);

        ModelDirectory.Materialize(store.Layout, store.Blobs, manifest);
        await store.WriteAsync(reference, manifest);

        var located = await ModelLocator.LocateAsync(store, reference.ToString());

        Assert.IsNotNull(located);
        Assert.AreEqual(ModelArtifactFormat.OnnxGenAiDirectory, located.Value.Artifacts.Format);
        Assert.IsTrue(located.Value.Artifacts.IsDirectory);
        Assert.AreEqual(ModelDirectory.GetDirectory(store.Layout, manifest), located.Value.Artifacts.ModelPath);

        Directory.Delete(root, recursive: true);
    }

    [TestMethod]
    public async Task LocateAsync_RefusesAnOnnxModelMissingAFile()
    {
        var root = TempRoot();
        var store = new ModelStore(root);
        var manifest = StandardManifest();
        var reference = ModelReference.Parse("hf:microsoft/Phi-3-mini-4k-instruct-onnx:cuda-int4-rtn-block-32");

        // Write all but the last blob.
        foreach (var layer in manifest.Layers.Take(manifest.Layers.Count - 1))
        {
            WriteBlob(store, layer.Digest, layer.SizeBytes);
        }

        await store.WriteAsync(reference, manifest);

        Assert.IsNull(await ModelLocator.LocateAsync(store, reference.ToString()));

        Directory.Delete(root, recursive: true);
    }

    [TestMethod]
    public async Task LocateAsync_HandsBackAnAudioCppDirectoryAndFamily()
    {
        var root = TempRoot();
        var store = new ModelStore(root);
        var manifest = new ModelManifest
        {
            Source = ModelSourceId.HuggingFace,
            Repository = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
            Revision = "abc123",
            PulledAt = DateTimeOffset.UnixEpoch,
            Format = ModelArtifactFormat.AudioCppDirectory,
            RuntimeFamily = "qwen3_tts",
            Layers =
            [
                new ModelLayer(ModelLayerRole.Model, "config.json", Digest('a'), 10),
                new ModelLayer(ModelLayerRole.Model, "model.safetensors", Digest('b'), 20),
            ],
        };
        var reference = ModelReference.Parse("hf:Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice");
        WriteEveryBlob(store, manifest);

        ModelDirectory.Materialize(store.Layout, store.Blobs, manifest);
        await store.WriteAsync(reference, manifest);

        var located = await ModelLocator.LocateAsync(store, reference.ToString());

        Assert.IsNotNull(located);
        Assert.AreEqual(ModelArtifactFormat.AudioCppDirectory, located.Value.Artifacts.Format);
        Assert.AreEqual("qwen3_tts", located.Value.Artifacts.RuntimeFamily);
        Assert.AreEqual(ModelDirectory.GetDirectory(store.Layout, manifest), located.Value.Artifacts.ModelPath);
        StringAssert.StartsWith(
            located.Value.Artifacts.ModelPath,
            store.Layout.DirectoryModelsPath,
            StringComparison.OrdinalIgnoreCase);

        Directory.Delete(root, recursive: true);
    }

    [TestMethod]
    public void ByHandleFileInformation_MatchesWin32AbiSizeAndFieldOffsets()
    {
        Assert.AreEqual(52, Marshal.SizeOf<ArtifactMaterializer.ByHandleFileInformation>());
        Assert.AreEqual(0, (int)Marshal.OffsetOf<ArtifactMaterializer.ByHandleFileInformation>(nameof(ArtifactMaterializer.ByHandleFileInformation.FileAttributes)));
        Assert.AreEqual(4, (int)Marshal.OffsetOf<ArtifactMaterializer.ByHandleFileInformation>(nameof(ArtifactMaterializer.ByHandleFileInformation.CreationTime)));
        Assert.AreEqual(12, (int)Marshal.OffsetOf<ArtifactMaterializer.ByHandleFileInformation>(nameof(ArtifactMaterializer.ByHandleFileInformation.LastAccessTime)));
        Assert.AreEqual(20, (int)Marshal.OffsetOf<ArtifactMaterializer.ByHandleFileInformation>(nameof(ArtifactMaterializer.ByHandleFileInformation.LastWriteTime)));
        Assert.AreEqual(28, (int)Marshal.OffsetOf<ArtifactMaterializer.ByHandleFileInformation>(nameof(ArtifactMaterializer.ByHandleFileInformation.VolumeSerialNumber)));
        Assert.AreEqual(32, (int)Marshal.OffsetOf<ArtifactMaterializer.ByHandleFileInformation>(nameof(ArtifactMaterializer.ByHandleFileInformation.FileSizeHigh)));
        Assert.AreEqual(36, (int)Marshal.OffsetOf<ArtifactMaterializer.ByHandleFileInformation>(nameof(ArtifactMaterializer.ByHandleFileInformation.FileSizeLow)));
        Assert.AreEqual(40, (int)Marshal.OffsetOf<ArtifactMaterializer.ByHandleFileInformation>(nameof(ArtifactMaterializer.ByHandleFileInformation.NumberOfLinks)));
        Assert.AreEqual(44, (int)Marshal.OffsetOf<ArtifactMaterializer.ByHandleFileInformation>(nameof(ArtifactMaterializer.ByHandleFileInformation.FileIndexHigh)));
        Assert.AreEqual(48, (int)Marshal.OffsetOf<ArtifactMaterializer.ByHandleFileInformation>(nameof(ArtifactMaterializer.ByHandleFileInformation.FileIndexLow)));
    }

    [TestMethod]
    public async Task LocateAsync_SteadyStateCopiedPresentationVerifiesViaStampWithoutReadingFileBytes()
    {
        var root = TempRoot();
        try
        {
            var store = new ModelStore(root);
            var manifest = StandardManifest();
            var reference = ModelReference.Parse("hf:microsoft/Phi-3-mini-4k-instruct-onnx:cuda-int4-rtn-block-32");
            WriteEveryBlob(store, manifest);
            await store.WriteAsync(reference, manifest);

            // Force non-hardlink copied presentation.
            var materialized = ArtifactMaterializer.MaterializeDirectory(
                store.Layout,
                store.Blobs,
                manifest,
                tryLink: static (_, _) => false);
            Assert.IsTrue(materialized.All(kind => kind == MaterializedPresentation.Copied));

            var canonicalDir = ModelDirectory.GetDirectory(store.Layout, manifest);
            var stampPath = ArtifactMaterializer.GetStampPath(canonicalDir);
            Assert.IsTrue(File.Exists(stampPath), "materialization must persist a presentation verification stamp");

            // Simulate a fresh process so verification must rely on the persisted on-disk stamp.
            ArtifactMaterializer.ClearStampCache();

            var weightsPath = Path.Combine(canonicalDir, "model.onnx.data");

            // Hold an exclusive FileShare.None handle on the copied weights file: any byte-level
            // stream open/comparison would fail with IOException, whereas O(1) stamp metadata
            // verification succeeds without opening or reading model bytes.
            using (new FileStream(weightsPath, FileMode.Open, FileAccess.Read, FileShare.None))
            {
                var first = await ModelLocator.LocateAsync(store, reference.ToString());
                var second = await ModelLocator.LocateAsync(store, reference.ToString());

                Assert.IsNotNull(first);
                Assert.IsNotNull(second);
                Assert.AreEqual(canonicalDir, first.Value.Artifacts.ModelPath);
                Assert.AreEqual(canonicalDir, second.Value.Artifacts.ModelPath);
            }

            // Tampering with the file invalidates the stamp and triggers rematerialization from the blob.
            await File.WriteAllBytesAsync(weightsPath, [9, 9, 9]);
            File.SetLastWriteTimeUtc(weightsPath, DateTime.UtcNow.AddSeconds(5));

            var healed = await ModelLocator.LocateAsync(store, reference.ToString());
            Assert.IsNotNull(healed);
            Assert.AreEqual(canonicalDir, healed.Value.Artifacts.ModelPath);
            Assert.AreEqual(30, new FileInfo(weightsPath).Length);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [TestMethod]
    public async Task TryResolveExistingArtifactsReadOnly_UsesStampWithoutReadingBytesAndNeverWrites()
    {
        var root = TempRoot();
        try
        {
            var store = new ModelStore(root);

            // 1. Stamped copied ONNX directory: repeated read-only lookup must validate via the
            //    O(1) PresentationStamp without opening or reading presentation/blob weight bytes.
            var onnxManifest = StandardManifest();
            WriteEveryBlob(store, onnxManifest);

            var onnxMaterialized = ArtifactMaterializer.MaterializeDirectory(
                store.Layout,
                store.Blobs,
                onnxManifest,
                tryLink: static (_, _) => false);
            Assert.IsTrue(onnxMaterialized.All(kind => kind == MaterializedPresentation.Copied));

            var onnxDir = ModelDirectory.GetDirectory(store.Layout, onnxManifest);
            var onnxStampPath = ArtifactMaterializer.GetStampPath(onnxDir);
            Assert.IsTrue(File.Exists(onnxStampPath));

            ArtifactMaterializer.ClearStampCache();

            var onnxWeightsPath = Path.Combine(onnxDir, "model.onnx.data");
            var onnxBlobPath = store.Blobs.GetPath(Digest('c'));

            using (new FileStream(onnxWeightsPath, FileMode.Open, FileAccess.Read, FileShare.None))
            using (new FileStream(onnxBlobPath, FileMode.Open, FileAccess.Read, FileShare.None))
            {
                var first = ModelLocator.TryResolveExistingArtifactsReadOnly(store, onnxManifest);
                var second = ModelLocator.TryResolveExistingArtifactsReadOnly(store, onnxManifest);

                Assert.IsNotNull(first);
                Assert.IsNotNull(second);
                Assert.AreEqual(onnxDir, first.ModelPath);
                Assert.AreEqual(onnxDir, second.ModelPath);
            }

            // 2. Stamped copied split GGUF presentation: repeated read-only lookup must likewise
            //    validate via PresentationStamp without reading shard or blob bytes.
            var splitManifest = new ModelManifest
            {
                Source = ModelSourceId.HuggingFace,
                Repository = "org/split-model",
                Revision = "rev1",
                Quantization = "Q4_0",
                PulledAt = DateTimeOffset.UnixEpoch,
                Layers =
                [
                    new ModelLayer(ModelLayerRole.Model, "split-00001-of-00002.gguf", Digest('e'), 64),
                    new ModelLayer(ModelLayerRole.Model, "split-00002-of-00002.gguf", Digest('f'), 64),
                ],
            };
            WriteEveryBlob(store, splitManifest);

            var splitMaterialized = ArtifactMaterializer.MaterializeSplit(
                store.Layout,
                store.Blobs,
                splitManifest,
                tryLink: static (_, _) => false);
            Assert.IsTrue(splitMaterialized.All(kind => kind == MaterializedPresentation.Copied));

            var splitDir = SplitModel.GetDirectory(store.Layout, splitManifest);
            var splitStampPath = ArtifactMaterializer.GetStampPath(splitDir);
            Assert.IsTrue(File.Exists(splitStampPath));

            ArtifactMaterializer.ClearStampCache();

            var shardTwoPath = Path.Combine(splitDir, "split-00002-of-00002.gguf");
            var shardTwoBlobPath = store.Blobs.GetPath(Digest('f'));
            var expectedSplitEntry = Path.Combine(splitDir, "split-00001-of-00002.gguf");

            using (new FileStream(shardTwoPath, FileMode.Open, FileAccess.Read, FileShare.None))
            using (new FileStream(shardTwoBlobPath, FileMode.Open, FileAccess.Read, FileShare.None))
            {
                var first = ModelLocator.TryResolveExistingArtifactsReadOnly(store, splitManifest);
                var second = ModelLocator.TryResolveExistingArtifactsReadOnly(store, splitManifest);

                Assert.IsNotNull(first);
                Assert.IsNotNull(second);
                Assert.AreEqual(expectedSplitEntry, first.ModelPath);
                Assert.AreEqual(expectedSplitEntry, second.ModelPath);
            }

            // 3. Unstamped presentation falls back to read-only byte comparison and writes ZERO stamp files.
            File.Delete(onnxStampPath);
            ArtifactMaterializer.ClearStampCache();

            var unstamped = ModelLocator.TryResolveExistingArtifactsReadOnly(store, onnxManifest);
            Assert.IsNotNull(unstamped);
            Assert.AreEqual(onnxDir, unstamped.ModelPath);
            Assert.IsFalse(File.Exists(onnxStampPath), "read-only lookup must never write a stamp file to disk.");

            // 4. Tampered stamped presentation returns null and never heals or overwrites files.
            await File.WriteAllBytesAsync(shardTwoPath, [9, 9, 9]);
            File.SetLastWriteTimeUtc(shardTwoPath, DateTime.UtcNow.AddSeconds(5));

            var tampered = ModelLocator.TryResolveExistingArtifactsReadOnly(store, splitManifest);
            Assert.IsNull(tampered);
            Assert.AreEqual(3, new FileInfo(shardTwoPath).Length, "read-only lookup must never rematerialize tampered files.");
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }
}
