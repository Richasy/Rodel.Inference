// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Runtime.LlamaCpp;

namespace Rodel.Inference.Tests;

[TestClass]
public sealed class LlamaServerDeviceListTests
{
    // Shaped exactly as llama.cpp/common/arg.cpp prints it: "  %s: %s (%zu MiB, %zu MiB free)".
    private const string CudaOutput = """
        ggml_cuda_init: GGML_CUDA_FORCE_MMQ:    no
        ggml_cuda_init: found 1 CUDA devices:
          Device 0: NVIDIA GeForce RTX 4070 Laptop GPU, compute capability 8.9, VMM: yes
        Available devices:
          CUDA0: NVIDIA GeForce RTX 4070 Laptop GPU (8188 MiB, 7213 MiB free)
        """;

    [TestMethod]
    public void Parse_ReadsTheDeviceLine()
    {
        var devices = LlamaServerDeviceList.Parse(CudaOutput);

        Assert.AreEqual(1, devices.Count);
        Assert.AreEqual("CUDA0", devices[0].Id);
        Assert.AreEqual("NVIDIA GeForce RTX 4070 Laptop GPU", devices[0].Name);
        Assert.AreEqual("cuda", devices[0].Backend);
    }

    [TestMethod]
    public void Parse_ConvertsMebibytesToBytes()
    {
        var devices = LlamaServerDeviceList.Parse(CudaOutput);

        Assert.AreEqual(8188UL * 1024 * 1024, devices[0].TotalMemoryBytes);
        Assert.AreEqual(7213UL * 1024 * 1024, devices[0].FreeMemoryBytes);
    }

    [TestMethod]
    public void Parse_IgnoresBannersThatShareTheStream()
    {
        // The "Device 0: ..." banner line is not a device entry. Matching on shape rather than on
        // position is what keeps a backend's chatter out of the device list.
        var devices = LlamaServerDeviceList.Parse(CudaOutput);

        Assert.AreEqual(1, devices.Count);
    }

    [TestMethod]
    public void Parse_ReadsEveryDeviceOnAMultiGpuHost()
    {
        // Aggregate VRAM does not imply a fit, so each device is kept separate all the way through
        // (llama.cpp#5848).
        var output = """
            Available devices:
              CUDA0: NVIDIA GeForce RTX 4090 (24564 MiB, 23000 MiB free)
              CUDA1: NVIDIA GeForce RTX 3060 (12288 MiB, 11000 MiB free)
            """;

        var devices = LlamaServerDeviceList.Parse(output);

        Assert.AreEqual(2, devices.Count);
        Assert.AreEqual("CUDA1", devices[1].Id);
        Assert.AreEqual(12288UL * 1024 * 1024, devices[1].TotalMemoryBytes);
    }

    [TestMethod]
    public void Parse_ReturnsNothingWhenNoDeviceWasListed()
    {
        // A machine with no accelerator prints the header and nothing else, which must read as
        // "no devices" rather than as a parse failure.
        var devices = LlamaServerDeviceList.Parse("Available devices:\n");

        Assert.AreEqual(0, devices.Count);
    }

    [TestMethod]
    public void Parse_MarksAnIntegratedDevice()
    {
        var output = "Available devices:\n  Vulkan0: AMD Radeon(TM) Graphics (16384 MiB, 15000 MiB free)\n";

        var devices = LlamaServerDeviceList.Parse(output);

        Assert.IsTrue(devices[0].IsIntegrated);
        Assert.AreEqual("vulkan", devices[0].Backend);
    }

    [TestMethod]
    public void Parse_DoesNotMarkADiscreteRadeonAsIntegrated()
    {
        var output = "Available devices:\n  ROCm0: AMD Radeon RX 7900 XTX (24560 MiB, 24000 MiB free)\n";

        var devices = LlamaServerDeviceList.Parse(output);

        Assert.IsFalse(devices[0].IsIntegrated);
        Assert.AreEqual("rocm", devices[0].Backend);
    }

    [TestMethod]
    public void ProbeArguments_StayOffTheNetwork()
    {
        // Without --offline a probe on a machine behind a proxy stalls instead of reporting that it
        // found nothing.
        CollectionAssert.Contains(LlamaServerDeviceList.ProbeArguments.ToArray(), "--offline");
        CollectionAssert.Contains(LlamaServerDeviceList.ProbeArguments.ToArray(), "--list-devices");
    }
}

[TestClass]
public sealed class AcceleratorProbeTests
{
    private static Func<string, bool> Present(params string[] names) =>
        path => names.Any(name => path.EndsWith(name, StringComparison.OrdinalIgnoreCase));

    [TestMethod]
    public void Detect_FindsNothingOnACpuOnlyHost()
    {
        var found = AcceleratorProbe.Detect(_ => false);

        if (OperatingSystem.IsMacOS())
        {
            CollectionAssert.Contains(found.ToArray(), AcceleratorKind.Metal);
            return;
        }

        Assert.AreEqual(0, found.Count);
    }

    [TestMethod]
    public void Detect_FindsCudaFromItsDriverLibrary()
    {
        if (OperatingSystem.IsMacOS())
        {
            Assert.Inconclusive("macOS reports Metal unconditionally.");
        }

        var found = AcceleratorProbe.Detect(Present("nvcuda.dll", "libcuda.so.1"));

        CollectionAssert.Contains(found.ToArray(), AcceleratorKind.Cuda);
    }

    [TestMethod]
    public void Detect_RanksVendorBackendsAheadOfVulkan()
    {
        // The payload resolver consumes this in order, and a vendor backend outperforms the
        // cross-vendor one on the same hardware.
        if (OperatingSystem.IsMacOS())
        {
            Assert.Inconclusive("macOS reports Metal unconditionally.");
        }

        var found = AcceleratorProbe
            .Detect(Present("nvcuda.dll", "libcuda.so.1", "vulkan-1.dll", "libvulkan.so.1"))
            .ToArray();

        Assert.IsLessThan(
            Array.IndexOf(found, AcceleratorKind.Vulkan),
            Array.IndexOf(found, AcceleratorKind.Cuda));
    }
}
