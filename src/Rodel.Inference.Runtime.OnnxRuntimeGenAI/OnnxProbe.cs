using System.Text.Json.Serialization;

namespace Rodel.Inference.Runtime.Onnx;

/// <summary>Whether the runtime was reached, and what stopped it when it was not.</summary>
/// <remarks>
/// Structured rather than inferred from an empty device list. "The payload was never installed",
/// "the payload would not load" and "the runtime answered and offered nothing" all produce no
/// devices, and only the last of them says anything about the hardware. Reading state out of free
/// text is how a confident wrong diagnosis gets made.
/// </remarks>
public enum OnnxProbeStatus
{
    /// <summary>The runtime was loaded and answered.</summary>
    Enumerated,

    /// <summary>No payload was installed, so nothing was asked.</summary>
    NoPayload,

    /// <summary>A payload was installed and could not be loaded.</summary>
    LoadFailed,

    /// <summary>The child process that would have asked did not produce an answer.</summary>
    WorkerFailed,
}

/// <summary>
/// Everything one machine can say about its ability to run ONNX models, captured in one pass.
/// </summary>
/// <remarks>
/// <para>
/// <b>This exists so that hardware nobody testing this owns can still be reasoned about.</b> Every
/// decision the ONNX backend makes — which execution provider to use, what it can hold, whether a
/// model may be admitted — is a function of what a machine reports. Serializing that report means
/// the report can be captured once on a real NPU machine, pasted back as a test fixture, and every
/// decision then asserted deterministically on a machine that has no NPU at all.
/// </para>
/// <para>
/// It is deliberately one document rather than several commands. Somebody holding the only NPU in
/// reach should visit it once; a probe that answers a third of the question and has to be re-run
/// with another flag is the worst version of this.
/// </para>
/// </remarks>
public sealed record OnnxProbe
{
    /// <summary>Schema version, so an old capture is recognised rather than misread.</summary>
    [JsonPropertyName("schema_version")]
    public int SchemaVersion { get; init; } = OnnxProbeDocument.CurrentSchemaVersion;

    /// <summary>When the machine was probed.</summary>
    [JsonPropertyName("captured_at")]
    public DateTimeOffset CapturedAt { get; init; }

    /// <summary>What the machine is, for reading a capture months later.</summary>
    [JsonPropertyName("machine")]
    public required OnnxProbeMachine Machine { get; init; }

    /// <summary>Whether the runtime was reached, and what stopped it when it was not.</summary>
    [JsonPropertyName("status")]
    public OnnxProbeStatus Status { get; init; } = OnnxProbeStatus.NoPayload;

    /// <summary>
    /// Neural processors Windows has a driver installed for.
    /// </summary>
    /// <remarks>
    /// Present is not the same as usable. This half comes from the driver registrations and says
    /// only that the hardware is there; <see cref="Devices"/> says whether anything can drive it.
    /// Reporting both is what separates "this machine has no NPU" from "this machine has an NPU
    /// whose execution provider was never delivered" — Foundry Local
    /// <see href="https://github.com/microsoft/Foundry-Local/issues/792">#792</see>, where the second
    /// silently presented as the first and the run quietly used a CPU model.
    /// </remarks>
    [JsonPropertyName("neural_processors")]
    public IReadOnlyList<NpuDevice> NeuralProcessors { get; init; } = [];

    /// <summary>
    /// The payload that answered, or null when none could be installed.
    /// </summary>
    [JsonPropertyName("payload")]
    public OnnxProbePayload? Payload { get; init; }

    /// <summary>
    /// The execution providers the installed runtime offers, verbatim.
    /// </summary>
    /// <remarks>
    /// The list ONNX Runtime itself reports. It is the authority on what can be requested, and
    /// asking for anything absent from it is the request that silently runs on the CPU instead.
    /// </remarks>
    [JsonPropertyName("available_providers")]
    public IReadOnlyList<string> AvailableProviders { get; init; } = [];

    /// <summary>
    /// Every execution-provider-and-device pairing the runtime enumerated.
    /// </summary>
    /// <remarks>
    /// This is the ONNX equivalent of <c>llama-server --list-devices</c>: the numbers come from the
    /// same code that will later run the model, rather than from a vendor library queried
    /// separately. An empty list with a neural processor present in
    /// <see cref="NeuralProcessors"/> is the diagnosis, not an absence of one.
    /// </remarks>
    [JsonPropertyName("devices")]
    public IReadOnlyList<OnnxEpDevice> Devices { get; init; } = [];

    /// <summary>
    /// Why the probe could not answer part of the question, when it could not.
    /// </summary>
    /// <remarks>
    /// Carried in the capture rather than printed and discarded, because a fixture that silently
    /// omits the half that failed would make the failure untestable.
    /// </remarks>
    [JsonPropertyName("problems")]
    public IReadOnlyList<string> Problems { get; init; } = [];
}

/// <summary>What machine a probe was taken on.</summary>
/// <param name="OperatingSystem">The OS description.</param>
/// <param name="OsArchitecture">The architecture the operating system runs as.</param>
/// <param name="ProcessArchitecture">The architecture the probing process ran as.</param>
/// <param name="ProcessorCount">Logical processor count.</param>
/// <remarks>
/// <b>Both architectures, because their disagreement is a whole failure mode.</b> An x64 process on
/// an ARM64 Copilot+ PC runs under emulation and cannot load the arm64 native library its neural
/// processor needs. Recording only the process's would report <c>X64</c> on a machine whose NPU is
/// unreachable for that exact reason, and nothing in the capture would explain it; recording only
/// the machine's would not explain it either.
/// </remarks>
public sealed record OnnxProbeMachine(
    string OperatingSystem,
    string OsArchitecture,
    string ProcessArchitecture,
    int ProcessorCount);

/// <summary>The native payload a probe used, and what it was verified against.</summary>
/// <param name="Id">The payload variant.</param>
/// <param name="Version">The upstream version it came from.</param>
/// <param name="Directory">Where it is installed.</param>
/// <param name="Assets">The archives it was composed from, with the digests they were checked against.</param>
public sealed record OnnxProbePayload(
    string Id,
    string Version,
    string Directory,
    IReadOnlyList<OnnxProbeAsset> Assets);

/// <summary>One archive a payload was composed from.</summary>
/// <param name="Name">The release asset name.</param>
/// <param name="Digest">The digest it was verified against, or null when there is no record.</param>
/// <param name="SizeBytes">Its size.</param>
public sealed record OnnxProbeAsset(string Name, string? Digest, long SizeBytes);

/// <summary>What kind of processor an execution provider was offered.</summary>
/// <remarks>
/// The three values ONNX Runtime itself uses, in its order: <c>OrtHardwareDeviceType</c> is CPU 0,
/// GPU 1, NPU 2. Mirrored rather than referenced so that this contract does not drag the ONNX
/// Runtime managed assembly into every project that reads a capture.
/// </remarks>
public enum OnnxDeviceType
{
    /// <summary>A central processor.</summary>
    Cpu,

    /// <summary>A graphics processor.</summary>
    Gpu,

    /// <summary>A neural processor.</summary>
    Npu,
}

/// <summary>
/// One execution provider paired with one device it can drive.
/// </summary>
/// <remarks>
/// A pairing rather than a device, because that is the unit ONNX Runtime works in: the same QNN
/// provider is offered separately for an NPU and for a GPU on the same system-on-chip, and picking
/// between them is precisely the choice that must not be left to a default. Upstream's own
/// <c>backend_type</c> setting for exactly this is ignored — onnxruntime-genai
/// <see href="https://github.com/microsoft/onnxruntime-genai/issues/1963">#1963</see> and
/// <see href="https://github.com/microsoft/onnxruntime-genai/issues/1728">#1728</see>.
/// </remarks>
/// <param name="ExecutionProvider">The provider's name, such as <c>QNNExecutionProvider</c>.</param>
/// <param name="ExecutionProviderVendor">The provider's vendor.</param>
/// <param name="DeviceType">What kind of processor it was offered.</param>
/// <param name="DeviceVendor">The device vendor's name as the runtime reports it.</param>
/// <param name="DeviceVendorId">The device's PCI vendor id.</param>
/// <param name="DeviceId">The device's PCI device id.</param>
/// <param name="Description">The device description the runtime reports, when it reports one.</param>
/// <param name="Metadata">Everything else the runtime attached to the device.</param>
/// <param name="ProviderMetadata">Everything the runtime attached to the provider, including its version.</param>
public sealed record OnnxEpDevice(
    string ExecutionProvider,
    string? ExecutionProviderVendor,
    OnnxDeviceType DeviceType,
    string? DeviceVendor,
    int DeviceVendorId,
    int DeviceId,
    string? Description,
    IReadOnlyDictionary<string, string> Metadata,
    IReadOnlyDictionary<string, string> ProviderMetadata);
