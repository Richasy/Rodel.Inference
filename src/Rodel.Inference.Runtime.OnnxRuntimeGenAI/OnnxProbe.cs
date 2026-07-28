using System.Text.Json.Serialization;

namespace Rodel.Inference.Runtime.Onnx;

/// <summary>Whether the runtime was reached, and what stopped it when it was not.</summary>
/// <remarks>
/// Structured rather than inferred from an empty device list. "No runtime was available",
/// "the runtime would not load" and "the runtime answered and offered nothing" all produce no
/// devices, and only the last of them says anything about the hardware. Reading state out of free
/// text is how a confident wrong diagnosis gets made.
/// </remarks>
public enum OnnxProbeStatus
{
    /// <summary>The runtime was loaded and answered.</summary>
    Enumerated,

    /// <summary>No ONNX Runtime was available at all, so nothing was asked.</summary>
    NoRuntime,

    /// <summary>A runtime was available and could not be loaded.</summary>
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
/// <para>
/// <b>Every list is null-guarded in its own setter rather than by a property initializer.</b> A
/// capture written by an older build simply omits fields a newer one added, and
/// <see cref="System.Text.Json"/> leaves an absent collection at <see langword="null"/> here rather
/// than at the initializer's empty list — so the guarantee has to be enforced where the value is
/// assigned. Reading a capture from a previous build is the entire point of the format, and this is
/// the difference between that working and a <see cref="NullReferenceException"/>.
/// </para>
/// </remarks>
public sealed record OnnxProbe
{
    private readonly IReadOnlyList<NpuDevice> _neuralProcessors = [];
    private readonly IReadOnlyList<OnnxProbeProviderPackage> _executionProviderPackages = [];
    private readonly IReadOnlyList<string> _availableProviders = [];
    private readonly IReadOnlyList<OnnxEpDevice> _devices = [];
    private readonly IReadOnlyList<string> _problems = [];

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
    public OnnxProbeStatus Status { get; init; } = OnnxProbeStatus.NoRuntime;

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
    public IReadOnlyList<NpuDevice> NeuralProcessors
    {
        get => _neuralProcessors;
        init => _neuralProcessors = value ?? [];
    }

    /// <summary>
    /// The payload that answered, or null when none could be installed.
    /// </summary>
    [JsonPropertyName("payload")]
    public OnnxProbePayload? Payload { get; init; }

    /// <summary>
    /// The ONNX Runtime that actually answered, and where it came from.
    /// </summary>
    /// <remarks>
    /// Separate from <see cref="Payload"/>, which describes what is installed on disk. Which
    /// runtime answered is the single fact that decides whether a vendor execution provider will
    /// load — measured on an AMD Ryzen AI 9 HX 370, the same providers registered against the
    /// upstream 1.28.0 release and against the Windows ML runtime gave one usable provider and a
    /// native crash at process exit in the first case, and every provider and a clean exit in the
    /// second.
    /// </remarks>
    [JsonPropertyName("runtime")]
    public OnnxProbeRuntime? Runtime { get; init; }

    /// <summary>
    /// Every execution provider Windows delivered, and what registering it did.
    /// </summary>
    /// <remarks>
    /// Carried in the capture because a provider that failed to register is invisible in
    /// <see cref="Devices"/> and indistinguishable there from one that was never delivered. An
    /// integrity or attribution step nobody can observe is one that can stop happening silently,
    /// which is Foundry Local
    /// <see href="https://github.com/microsoft/Foundry-Local/issues/906">#906</see>.
    /// </remarks>
    [JsonPropertyName("execution_provider_packages")]
    public IReadOnlyList<OnnxProbeProviderPackage> ExecutionProviderPackages
    {
        get => _executionProviderPackages;
        init => _executionProviderPackages = value ?? [];
    }

    /// <summary>
    /// The execution providers the installed runtime offers, verbatim.
    /// </summary>
    /// <remarks>
    /// The list ONNX Runtime itself reports. It is the authority on what can be requested, and
    /// asking for anything absent from it is the request that silently runs on the CPU instead.
    /// </remarks>
    [JsonPropertyName("available_providers")]
    public IReadOnlyList<string> AvailableProviders
    {
        get => _availableProviders;
        init => _availableProviders = value ?? [];
    }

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
    public IReadOnlyList<OnnxEpDevice> Devices
    {
        get => _devices;
        init => _devices = value ?? [];
    }

    /// <summary>
    /// Why the probe could not answer part of the question, when it could not.
    /// </summary>
    /// <remarks>
    /// Carried in the capture rather than printed and discarded, because a fixture that silently
    /// omits the half that failed would make the failure untestable.
    /// </remarks>
    [JsonPropertyName("problems")]
    public IReadOnlyList<string> Problems
    {
        get => _problems;
        init => _problems = value ?? [];
    }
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

/// <summary>Where the ONNX Runtime that answered came from.</summary>
public enum OnnxRuntimeSource
{
    /// <summary>An upstream release this project downloaded and verified against its digest.</summary>
    Payload,

    /// <summary>The shared runtime Windows ML delivers as a signed package.</summary>
    WindowsMl,
}

/// <summary>The ONNX Runtime that answered a probe.</summary>
/// <param name="Source">Where it came from.</param>
/// <param name="Version">The version the runtime reports about itself.</param>
/// <param name="Directory">The directory it was loaded from.</param>
/// <param name="Package">The delivering package, when Windows delivered it.</param>
/// <param name="MaxIrVersion">
/// The highest ONNX IR version it accepts, or null when that could not be established.
/// </param>
/// <remarks>
/// The IR ceiling is carried because it is a real limit with a real victim and no API reports it.
/// Measured on this project's own hardware: the runtime Windows ML delivers accepts at most IR 11
/// while upstream 1.28.0 accepts IR 13, and the AMD neural-processor models declare IR 13 — so the
/// runtime carrying the execution provider a model needs can be the one that refuses to load it.
/// </remarks>
public sealed record OnnxProbeRuntime(
    OnnxRuntimeSource Source,
    string Version,
    string Directory,
    string? Package,
    int? MaxIrVersion = null);

/// <summary>One execution provider Windows delivered, and what registering it did.</summary>
/// <param name="Provider">The provider's name, as its package declares it.</param>
/// <param name="Package">The package that published it.</param>
/// <param name="PackageVersion">That package's version.</param>
/// <param name="LibraryPath">The library that was registered.</param>
/// <param name="Problem">Why registration failed, or null when it succeeded.</param>
public sealed record OnnxProbeProviderPackage(
    string Provider,
    string Package,
    string PackageVersion,
    string LibraryPath,
    string? Problem);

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
