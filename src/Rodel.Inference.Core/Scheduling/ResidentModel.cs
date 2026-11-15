// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference.Core;

/// <summary>
/// A model the scheduler is holding in memory, as the policy sees it.
/// </summary>
/// <remarks>
/// <para>
/// The residency key is the pair <see cref="Model"/> plus <see cref="LoadOptions"/>, not the model
/// alone. Two workers for one model under different options are a legitimate state whenever both
/// fit, and refusing it would mean reloading on every switch between two callers that disagree
/// about one setting — the shape of ollama
/// <see href="https://github.com/ollama/ollama/issues/8903">#8903</see>.
/// </para>
/// <para>
/// <see cref="DeviceMemoryBytes"/> is what the worker <em>reported allocating</em>, not what was
/// predicted for it. Once a worker exists its cost is a fact, and the two numbers are known to
/// differ: at full offload llama.cpp keeps the token embedding in host memory, so the prediction
/// over-states device usage. See ADR 0003 D3.
/// </para>
/// </remarks>
/// <param name="Model">Which model is resident.</param>
/// <param name="LoadOptions">The options the worker was started with.</param>
/// <param name="DeviceMemoryBytes">Measured device memory per device id.</param>
/// <param name="ActiveLeases">Callers currently holding this worker.</param>
/// <param name="LastUsed">When the last lease was released, or when the worker became ready.</param>
/// <param name="DeviceMemoryKnown">
/// Whether <paramref name="DeviceMemoryBytes"/> is a measurement rather than an absence of one. A
/// resident whose device footprint could not be measured — the ONNX Runtime backend when NVML is
/// unavailable — is excluded from automatic eviction candidates, because unloading it to make room
/// might free nothing. It is still expired by keep-alive and unloaded on explicit demand.
/// </param>
public sealed record ResidentModel(
    ModelId Model,
    ModelLoadOptions LoadOptions,
    IReadOnlyDictionary<string, ulong> DeviceMemoryBytes,
    int ActiveLeases,
    DateTimeOffset LastUsed,
    bool DeviceMemoryKnown = true)
{
    /// <summary>
    /// Which backend runtime holds this worker, as the runtime's stable <see cref="IInferenceRuntime.Id"/>.
    /// </summary>
    /// <remarks>
    /// One resident table spans every backend, so a resident has to say which one it belongs to:
    /// two backends must never reuse each other's worker, and <c>/ps</c> and diagnostics stay
    /// explainable only when the backend is on the record. Empty for a scheduler built with a single
    /// runtime, where there is only one backend to name.
    /// </remarks>
    public string Backend { get; init; } = string.Empty;

    /// <summary>Whether this worker is serving a request and therefore may not be evicted.</summary>
    /// <remarks>
    /// Evicting a busy worker interrupts the request it is serving. llama.cpp's router does exactly
    /// that and its users filed it twice —
    /// <see href="https://github.com/ggml-org/llama.cpp/issues/21678">#21678</see> and
    /// <see href="https://github.com/ggml-org/llama.cpp/pull/23640">#23640</see> — with the same
    /// remedy both times: wait for it to finish rather than stopping active work.
    /// </remarks>
    public bool IsBusy => ActiveLeases > 0;
}

/// <summary>
/// Everything the scheduling policy is allowed to look at.
/// </summary>
/// <remarks>
/// A snapshot rather than live state, so the decision is a pure function of its input and can be
/// asserted exhaustively without a GPU, a worker or a clock. The hardware is re-probed for every
/// snapshot because another process takes device memory between two loads, which is ollama
/// <see href="https://github.com/ollama/ollama/issues/3765">#3765</see>.
/// </remarks>
/// <param name="Hardware">Freshly probed devices and their free memory.</param>
/// <param name="Residents">Models currently held in memory.</param>
public sealed record SchedulerSnapshot(
    HardwareProfile Hardware,
    IReadOnlyList<ResidentModel> Residents);
