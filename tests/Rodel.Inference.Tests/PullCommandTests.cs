// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;
using Rodel.Inference.Server;

namespace Rodel.Inference.Tests;

[TestClass]
public sealed class PullCommandTests
{
    [TestMethod]
    public void DescribeNextStep_DoesNotRecommendChatForASpeechModel()
    {
        var manifest = new ModelManifest
        {
            Source = ModelSourceId.HuggingFace,
            Repository = "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
            Revision = "abc",
            PulledAt = DateTimeOffset.UnixEpoch,
            Format = ModelArtifactFormat.AudioCppDirectory,
            RuntimeFamily = "qwen3_tts",
            Layers = [],
        };

        Assert.IsNull(PullCommand.DescribeNextStep(
            manifest,
            ModelReference.Parse("hf:Qwen/Qwen3-TTS-12Hz-0.6B-Base")));
    }
}
