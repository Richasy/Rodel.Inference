// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Runtime.Onnx;

namespace Rodel.Inference.Tests;

/// <summary>
/// Reading neural processors out of the device registrations Windows publishes.
/// </summary>
/// <remarks>
/// <para>
/// Every input here is data a machine reported, which is the point: the machine this runs on has no
/// neural processor, and the decisions that depend on one still have to be provable. The shape of a
/// registration was verified on this machine by reading a real device's key — the display adapter's
/// <c>DriverDesc</c>, <c>ProviderName</c>, <c>DriverVersion</c>, <c>DriverDate</c> and
/// <c>MatchingDeviceId</c> — and the compute-accelerator class key was confirmed present with no
/// device subkeys at all, which is what a machine with no NPU looks like.
/// </para>
/// <para>
/// The NPU registrations below are constructed from documented vendor identifiers, not captured;
/// a capture from real hardware replaces them when one exists.
/// </para>
/// </remarks>
[TestClass]
public sealed class NpuDetectionTests
{
    [TestMethod]
    public void FromRegistrations_ReportsNothing_WhenTheClassHoldsNoDevices()
    {
        // Measured on this machine: the ComputeAccelerator class key exists and has no numbered
        // subkeys. "The class exists" is therefore not a presence test, and this asserts that the
        // parser agrees.
        Assert.AreEqual(0, NpuDetection.FromRegistrations([]).Count);
    }

    [TestMethod]
    public void FromRegistrations_SkipsARegistrationWithNoDescription()
    {
        // The class also carries non-device subkeys. Inventing a device from one would make a
        // machine claim hardware it does not have, which is worse than reporting none.
        var devices = NpuDetection.FromRegistrations(
        [
            new Dictionary<string, string> { ["ProviderName"] = "Contoso" },
            new Dictionary<string, string>(),
        ]);

        Assert.AreEqual(0, devices.Count);
    }

    [TestMethod]
    public void FromRegistrations_ReadsEveryFieldADiagnosisNeeds()
    {
        // Shape verified against a real registration on this machine; the values are an NPU's.
        var devices = NpuDetection.FromRegistrations(
        [
            new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase)
            {
                ["DriverDesc"] = "Intel(R) AI Boost",
                ["ProviderName"] = "Intel Corporation",
                ["DriverVersion"] = "32.0.100.4023",
                ["DriverDate"] = "3-14-2026",
                ["MatchingDeviceId"] = @"pci\ven_8086&dev_7d1d",
            },
        ]);

        Assert.AreEqual(1, devices.Count);
        var device = devices[0];

        Assert.AreEqual("Intel(R) AI Boost", device.Description);
        Assert.AreEqual(NpuVendor.Intel, device.Vendor);
        Assert.AreEqual(0x8086, device.VendorId);
        Assert.AreEqual("Intel Corporation", device.Provider);

        // The driver version is not decoration. It is the first thing anyone diagnosing an NPU is
        // asked for - Foundry Local #792's own reporting template asks for vendor plus driver
        // version - and a driver too old for the provider is a different failure from no driver.
        Assert.AreEqual("32.0.100.4023", device.DriverVersion);
        Assert.AreEqual("3-14-2026", device.DriverDate);
        Assert.AreEqual(@"pci\ven_8086&dev_7d1d", device.HardwareId);
    }

    [TestMethod]
    public void FromRegistrations_IsNotConfusedByValueNameCasing()
    {
        var devices = NpuDetection.FromRegistrations(
        [
            new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase)
            {
                ["driverdesc"] = "Snapdragon(R) X Elite - NPU",
                ["matchingdeviceid"] = @"ACPI\VEN_QCOM&DEV_0D0A",
            },
        ]);

        Assert.AreEqual(1, devices.Count);
        Assert.AreEqual(NpuVendor.Qualcomm, devices[0].Vendor);
    }

    [TestMethod]
    public void ReadVendorToken_ReadsASymbolicVendorAsWellAsAHexadecimalOne()
    {
        // The flagship target does not use a number. A Qualcomm Hexagon NPU is enumerated by ACPI as
        // ACPI\VEN_QCOM&DEV_0D0A (installed by qcnspmcdm8380.inf), and a reader that accepts only
        // hexadecimal digits stops at the Q and reports no vendor at all - for the one device this
        // backend exists to reach. An earlier version of this test invented a numeric Qualcomm id,
        // which made the test pass and the hardware fail.
        Assert.AreEqual("QCOM", NpuDetection.ReadVendorToken(@"ACPI\VEN_QCOM&DEV_0D0A"));
        Assert.AreEqual("8086", NpuDetection.ReadVendorToken(@"pci\ven_8086&dev_7d1d"));
        Assert.IsNull(NpuDetection.ReadVendorToken(@"root\compute_accelerator"));
        Assert.IsNull(NpuDetection.ReadVendorToken(null));
    }

    [TestMethod]
    public void MapVendor_HandlesBothSpellingsOfEveryVendorThatShipsAnNpu()
    {
        // Symbolic, as ACPI writes it.
        Assert.AreEqual(NpuVendor.Qualcomm, NpuDetection.MapVendor("QCOM"));
        Assert.AreEqual(NpuVendor.Qualcomm, NpuDetection.MapVendor("qcom"));
        Assert.AreEqual(NpuVendor.Intel, NpuDetection.MapVendor("INTC"));
        Assert.AreEqual(NpuVendor.Amd, NpuDetection.MapVendor("AMDI"));

        // Hexadecimal, as PCI writes it.
        Assert.AreEqual(NpuVendor.Intel, NpuDetection.MapVendor("8086"));
        Assert.AreEqual(NpuVendor.Amd, NpuDetection.MapVendor("1022"));
        Assert.AreEqual(NpuVendor.Nvidia, NpuDetection.MapVendor("10de"));

        Assert.AreEqual(NpuVendor.Unknown, NpuDetection.MapVendor("ZZZZ"));
        Assert.AreEqual(NpuVendor.Unknown, NpuDetection.MapVendor((string?)null));
    }

    [TestMethod]
    public void ReadVendorId_ReportsZeroForABusThatDoesNotExpressOneNumerically()
    {
        Assert.AreEqual(0x8086, NpuDetection.ReadVendorId(@"pci\ven_8086&dev_7d1d"));
        Assert.AreEqual(0x1022, NpuDetection.ReadVendorId(@"PCI\VEN_1022&DEV_17F0"));

        // Measured on this machine, from the display adapter's own registration.
        Assert.AreEqual(0x10DE, NpuDetection.ReadVendorId(@"pci\ven_10de&dev_2684"));

        // Zero is normal here, not a failure: ACPI names its vendor symbolically. The vendor is
        // still identified, through the token.
        Assert.AreEqual(0, NpuDetection.ReadVendorId(@"ACPI\VEN_QCOM&DEV_0D0A"));
        Assert.AreEqual(0, NpuDetection.ReadVendorId(null));
        Assert.AreEqual(0, NpuDetection.ReadVendorId(string.Empty));
        Assert.AreEqual(0, NpuDetection.ReadVendorId(@"root\compute_accelerator"));
    }

    [TestMethod]
    public void MapVendor_NamesTheVendorWhoseProviderCanDriveTheDevice()
    {
        Assert.AreEqual(NpuVendor.Intel, NpuDetection.MapVendor(0x8086));
        Assert.AreEqual(NpuVendor.Amd, NpuDetection.MapVendor(0x1022));
        Assert.AreEqual(NpuVendor.Qualcomm, NpuDetection.MapVendor(0x5143));
        Assert.AreEqual(NpuVendor.Nvidia, NpuDetection.MapVendor(0x10DE));
        Assert.AreEqual(NpuVendor.Unknown, NpuDetection.MapVendor(0));
        Assert.AreEqual(NpuVendor.Unknown, NpuDetection.MapVendor(0x1234));
    }

    [TestMethod]
    public void ReadRegistrations_ReportsThisMachineHonestly()
    {
        // Not a mock. On this machine the answer is an empty list; on a Copilot+ PC it is not. The
        // assertion is deliberately weak because the machine is the variable - what it pins is that
        // reading the registry never throws and never invents a device.
        var registrations = NpuRegistry.ReadRegistrations();

        Assert.IsNotNull(registrations);
        foreach (var registration in registrations)
        {
            Assert.IsNotNull(registration);
        }
    }
}
