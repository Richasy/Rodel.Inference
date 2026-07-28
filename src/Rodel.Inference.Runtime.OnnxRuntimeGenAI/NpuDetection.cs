using System.Globalization;

namespace Rodel.Inference.Runtime.Onnx;

/// <summary>Who made a neural processor, identified by its PCI vendor id.</summary>
/// <remarks>
/// The vendor decides which execution provider can drive the device, so it is a fact the selector
/// needs rather than a label for display. It is read from the hardware id rather than from the
/// driver's own name, because the name is free text a vendor changes between driver releases.
/// </remarks>
public enum NpuVendor
{
    /// <summary>The hardware id named a vendor this project does not recognise.</summary>
    Unknown,

    /// <summary>Qualcomm — Hexagon, driven by the QNN execution provider.</summary>
    Qualcomm,

    /// <summary>Intel — AI Boost, driven by the OpenVINO execution provider.</summary>
    Intel,

    /// <summary>AMD — XDNA, driven by the VitisAI execution provider.</summary>
    Amd,

    /// <summary>NVIDIA. Present for completeness; NVIDIA ships no NPU under this class.</summary>
    Nvidia,
}

/// <summary>
/// A neural processor Windows has a driver installed for.
/// </summary>
/// <remarks>
/// <para>
/// This describes what is <em>present</em>, which is a different question from what can be
/// <em>used</em>. An NPU with a working driver is still unusable when its execution provider has
/// not been delivered, and that gap is the single loudest failure in this space: Foundry Local
/// <see href="https://github.com/microsoft/Foundry-Local/issues/792">#792</see> is NPU variants
/// disappearing from a catalog because the provider arrives over Windows Update, with the run then
/// resolving silently to a CPU build.
/// </para>
/// <para>
/// The driver version is carried because it is the first thing anyone diagnosing an NPU is asked
/// for — #792's own reporting template asks for "NPU vendor + driver version" — and because a
/// driver too old for the provider is a distinct failure from no driver at all.
/// </para>
/// </remarks>
/// <param name="Description">The driver's own name for the device, such as <c>Intel(R) AI Boost</c>.</param>
/// <param name="Vendor">Which vendor's provider can drive it.</param>
/// <param name="VendorId">The PCI vendor id from the hardware id, or zero when it carried none.</param>
/// <param name="Provider">The driver publisher, as the driver package declares it.</param>
/// <param name="DriverVersion">The installed driver version.</param>
/// <param name="DriverDate">The installed driver's date, as the driver package declares it.</param>
/// <param name="HardwareId">The matching hardware id, such as <c>pci\ven_8086&amp;dev_7d1d</c>.</param>
public sealed record NpuDevice(
    string Description,
    NpuVendor Vendor,
    int VendorId,
    string? Provider,
    string? DriverVersion,
    string? DriverDate,
    string? HardwareId);

/// <summary>
/// Reads neural processors out of the device registrations Windows publishes for them.
/// </summary>
/// <remarks>
/// <para>
/// Windows gives NPUs their own setup class, <c>ComputeAccelerator</c>
/// (<c>{f01a9d53-3ff6-48d2-9f97-c8a7004be10c}</c>, shown in Device Manager as "Neural processors"),
/// and each installed device leaves a numbered subkey under it carrying the driver's description,
/// publisher, version, date and matching hardware id. Reading those is enough to answer "is there
/// an NPU, whose, and how old is its driver" — with no vendor library loaded, no COM, and nothing
/// that could fault.
/// </para>
/// <para>
/// <b>Why not DXCore.</b> Enumerating adapters with
/// <c>DXCORE_ADAPTER_ATTRIBUTE_D3D12_GENERIC_ML</c> is the answer usually given, and it needs
/// <c>dxcore.dll</c> — which does not exist on every Windows SKU. ONNX Runtime 1.22 took a hard
/// dependency on it and broke on Windows Server with a <c>DllNotFoundException</c>
/// (<see href="https://github.com/microsoft/onnxruntime/issues/24771">#24771</see>). A registry read
/// cannot fail that way, and it additionally yields the driver version, which DXCore does not.
/// </para>
/// <para>
/// Parsing is separated from reading so it can be exercised against what a real NPU machine
/// reported, on a machine that has none. That is not a convenience: every decision downstream of
/// this — which provider to prefer, whether a driver is old enough to explain a failure — would
/// otherwise be reachable only on hardware the tests cannot assume.
/// </para>
/// </remarks>
public static class NpuDetection
{
    /// <summary>The Windows setup class neural processors are registered under.</summary>
    /// <remarks>
    /// Shown in Device Manager as "Neural processors"; its <c>ClassDesc</c> reads
    /// <c>@c_computeaccelerator.inf,%ClassDesc%;Neural processors</c>. Verified by reading the class
    /// key on a machine with no NPU, where it is present and holds no device subkeys at all — which
    /// is what makes "the class exists" useless as a presence test and the subkeys the real answer.
    /// </remarks>
    public const string ComputeAcceleratorClassGuid = "{f01a9d53-3ff6-48d2-9f97-c8a7004be10c}";

    /// <summary>The value naming the device.</summary>
    public const string DescriptionValue = "DriverDesc";

    /// <summary>The value naming the driver publisher.</summary>
    public const string ProviderValue = "ProviderName";

    /// <summary>The value carrying the installed driver version.</summary>
    public const string DriverVersionValue = "DriverVersion";

    /// <summary>The value carrying the installed driver date.</summary>
    public const string DriverDateValue = "DriverDate";

    /// <summary>The value carrying the hardware id the driver was matched on.</summary>
    public const string HardwareIdValue = "MatchingDeviceId";

    /// <summary>
    /// Turns raw device registrations into the neural processors they describe.
    /// </summary>
    /// <param name="registrations">
    /// One dictionary per numbered subkey of the compute-accelerator class, holding that key's
    /// values verbatim.
    /// </param>
    /// <returns>The devices found, in the order they were registered.</returns>
    /// <remarks>
    /// A registration with no description is skipped rather than reported as an unnamed device:
    /// the class also holds a <c>Configuration</c> subkey that is not a device, and inventing an
    /// NPU from it would make a machine claim hardware it does not have.
    /// </remarks>
    public static IReadOnlyList<NpuDevice> FromRegistrations(
        IEnumerable<IReadOnlyDictionary<string, string>> registrations)
    {
        ArgumentNullException.ThrowIfNull(registrations);

        var devices = new List<NpuDevice>();

        foreach (var registration in registrations)
        {
            if (Read(registration, DescriptionValue) is not { Length: > 0 } description)
            {
                continue;
            }

            var hardwareId = Read(registration, HardwareIdValue);
            var vendorId = ReadVendorId(hardwareId);

            devices.Add(new NpuDevice(
                description,
                MapVendor(vendorId),
                vendorId,
                Read(registration, ProviderValue),
                Read(registration, DriverVersionValue),
                Read(registration, DriverDateValue),
                hardwareId));
        }

        return devices;
    }

    /// <summary>
    /// Reads the PCI vendor id out of a hardware id.
    /// </summary>
    /// <param name="hardwareId">The hardware id, such as <c>pci\ven_8086&amp;dev_7d1d</c>.</param>
    /// <returns>The vendor id, or zero when the id carries none.</returns>
    /// <remarks>
    /// Also accepts the <c>ACPI\VEN_</c> form, which is how a device on a system-on-chip is
    /// registered rather than on a PCI bus — the Qualcomm case, and therefore the one that matters
    /// most here.
    /// </remarks>
    public static int ReadVendorId(string? hardwareId)
    {
        if (string.IsNullOrEmpty(hardwareId))
        {
            return 0;
        }

        const string Marker = "ven_";
        var start = hardwareId.IndexOf(Marker, StringComparison.OrdinalIgnoreCase);
        if (start < 0)
        {
            return 0;
        }

        start += Marker.Length;

        var end = start;
        while (end < hardwareId.Length && Uri.IsHexDigit(hardwareId[end]))
        {
            end++;
        }

        return end > start
            && int.TryParse(
                hardwareId.AsSpan(start, end - start),
                NumberStyles.HexNumber,
                CultureInfo.InvariantCulture,
                out var value)
            ? value
            : 0;
    }

    /// <summary>
    /// Maps a PCI vendor id onto the vendor whose execution provider drives it.
    /// </summary>
    /// <param name="vendorId">The PCI vendor id.</param>
    /// <returns>The vendor, or <see cref="NpuVendor.Unknown"/>.</returns>
    public static NpuVendor MapVendor(int vendorId) => vendorId switch
    {
        0x8086 => NpuVendor.Intel,
        0x1022 or 0x1002 => NpuVendor.Amd,
        0x5143 => NpuVendor.Qualcomm,
        0x10DE => NpuVendor.Nvidia,
        _ => NpuVendor.Unknown,
    };

    private static string? Read(IReadOnlyDictionary<string, string> registration, string name) =>
        registration.TryGetValue(name, out var value) && value.Length > 0 ? value : null;
}
