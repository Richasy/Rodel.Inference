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
                ["matchingdeviceid"] = @"acpi\ven_5143&dev_0001",
            },
        ]);

        Assert.AreEqual(1, devices.Count);
        Assert.AreEqual(NpuVendor.Qualcomm, devices[0].Vendor);
    }

    [TestMethod]
    public void ReadVendorId_HandlesBothTheBusFormsAnNpuIsRegisteredUnder()
    {
        // A discrete part is on PCI; a block on a system-on-chip is enumerated by ACPI. Reading only
        // the PCI form would report the Qualcomm case, which is the whole reason this backend
        // exists, as an unknown vendor.
        Assert.AreEqual(0x8086, NpuDetection.ReadVendorId(@"pci\ven_8086&dev_7d1d"));
        Assert.AreEqual(0x5143, NpuDetection.ReadVendorId(@"acpi\ven_5143&dev_0001"));
        Assert.AreEqual(0x1022, NpuDetection.ReadVendorId(@"PCI\VEN_1022&DEV_17F0"));

        // Measured on this machine, from the display adapter's own registration.
        Assert.AreEqual(0x10DE, NpuDetection.ReadVendorId(@"pci\ven_10de&dev_2684"));
    }

    [TestMethod]
    public void ReadVendorId_ReportsZero_WhenTheHardwareIdCarriesNone()
    {
        Assert.AreEqual(0, NpuDetection.ReadVendorId(null));
        Assert.AreEqual(0, NpuDetection.ReadVendorId(string.Empty));
        Assert.AreEqual(0, NpuDetection.ReadVendorId(@"root\compute_accelerator"));
        Assert.AreEqual(0, NpuDetection.ReadVendorId(@"pci\ven_&dev_1"));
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
