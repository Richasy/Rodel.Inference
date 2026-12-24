// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Runtime.LlamaCpp;

namespace Rodel.Inference.Tests;

/// <summary>
/// Accelerator detection is a file-presence test, so the first candidate can be wrong in a way that
/// reports nothing. Measured on a Quadro P620 with driver 516.40 (ceiling CUDA 11.7) and the CUDA
/// 13.3 payload: installed, verified, ran, and printed an empty device list with no error, while the
/// Vulkan payload on the same machine reported `Vulkan0: Quadro P620 (2191 MiB)`.
/// </summary>
[TestClass]
public sealed class PayloadCandidateTests
{
    private static string TempRoot()
    {
        var path = Path.Combine(Path.GetTempPath(), "rin-payload-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(path);
        return path;
    }

    private static void Install(string root, LlamaCppPayloadId id, string build)
    {
        var directory = Path.Combine(root, $"{build}-{id}");
        Directory.CreateDirectory(directory);
        File.WriteAllText(Path.Combine(directory, "llama-server.exe"), "stub");
    }

    [TestMethod]
    public void FindAllInstalled_ReturnsEveryCandidateInPreferenceOrder()
    {
        var root = TempRoot();
        using var http = new HttpClient();
        var store = new LlamaCppPayloadStore(http, root);

        Install(root, new LlamaCppPayloadId("win", "vulkan", "x64"), "b10142");
        Install(root, LlamaCppPayloadId.Cpu("win", "x64"), "b10142");

        var found = store.FindAllInstalled(
            [new LlamaCppPayloadId("win", "cuda-13.3", "x64"), new LlamaCppPayloadId("win", "vulkan", "x64"), LlamaCppPayloadId.Cpu("win", "x64")],
            build: null);

        // The CUDA payload is preferred and absent; the rest come back in order so a caller can walk
        // past one that turns out to be blind.
        CollectionAssert.AreEqual(
            new[] { new LlamaCppPayloadId("win", "vulkan", "x64"), LlamaCppPayloadId.Cpu("win", "x64") },
            found.Select(p => p.Id).ToArray());

        Directory.Delete(root, recursive: true);
    }

    [TestMethod]
    public void FindAllInstalled_IsEmptyWhenNothingIsInstalled()
    {
        var root = TempRoot();
        using var http = new HttpClient();
        var store = new LlamaCppPayloadStore(http, root);

        Assert.AreEqual(0, store.FindAllInstalled([LlamaCppPayloadId.Cpu("win", "x64")], build: null).Count);

        Directory.Delete(root, recursive: true);
    }

    [TestMethod]
    public void Resolve_AlwaysEndsAtCpu()
    {
        // The walk past blind payloads relies on this: the last candidate is one that legitimately
        // enumerates no accelerator, so there is always somewhere to stop.
        foreach (var accelerators in new[]
        {
            new[] { AcceleratorKind.Cuda },
            [AcceleratorKind.Vulkan],
            [AcceleratorKind.Cuda, AcceleratorKind.Vulkan],
            System.Array.Empty<AcceleratorKind>(),
        })
        {
            var candidates = LlamaCppPayloadResolver.Resolve(accelerators, architecture: System.Runtime.InteropServices.Architecture.X64);

            Assert.AreEqual(
                LlamaCppPayloadId.Cpu("win", "x64"),
                candidates[^1],
                string.Join(", ", accelerators));
        }
    }
}
