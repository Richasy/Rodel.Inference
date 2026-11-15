// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Text.Json.Serialization;

namespace Rodel.Inference.Core;

/// <summary>
/// What a daemon is holding in memory, as <c>/ps</c> reports it.
/// </summary>
/// <remarks>
/// <para>
/// Beside <see cref="DaemonIdentity"/> rather than with the OpenAI DTOs, because it is the same
/// kind of thing: part of the daemon's own control plane, not a wire format borrowed from anybody.
/// It has three readers — the daemon that writes it, the command line that prints it, and the tray
/// that renders it — and a shape with three hand-written copies is three things that can drift.
/// </para>
/// <para>
/// Deliberately not shaped like ollama's <c>/api/ps</c>. Claiming a competitor's protocol means
/// implementing all of it, and a route that half-matches is worse than one that plainly does not.
/// </para>
/// </remarks>
public sealed class DaemonResidency
{
    /// <summary>The models currently held.</summary>
    [JsonPropertyName("models")]
    public List<ResidentModelReport> Models { get; set; } = [];
}

/// <summary>One model a daemon is holding.</summary>
public sealed class ResidentModelReport
{
    /// <summary>The model reference, as it was asked for.</summary>
    [JsonPropertyName("model")]
    public string Model { get; set; } = string.Empty;

    /// <summary>The immutable content digest the reference resolved to.</summary>
    [JsonPropertyName("digest")]
    public string? Digest { get; set; }

    /// <summary>Measured bytes held, per device.</summary>
    /// <remarks>
    /// Measured, not predicted. Showing a state the runtime is not in is Jan
    /// <a href="https://github.com/janhq/jan/issues/8517">#8517</a>, a model displayed as loaded
    /// while device memory was empty.
    /// </remarks>
    [JsonPropertyName("device_memory_bytes")]
    public Dictionary<string, ulong> DeviceMemoryBytes { get; set; } = [];

    /// <summary>How many requests are in flight against it.</summary>
    [JsonPropertyName("active_requests")]
    public int ActiveRequests { get; set; }

    /// <summary>The context length it was loaded with, or null for the backend's default.</summary>
    [JsonPropertyName("context_length")]
    public int? ContextLength { get; set; }

    /// <summary>How long it is held after the last use.</summary>
    [JsonPropertyName("keep_alive_seconds")]
    public double KeepAliveSeconds { get; set; }

    /// <summary>When it was last used.</summary>
    [JsonPropertyName("last_used")]
    public DateTimeOffset LastUsed { get; set; }
}

/// <summary>A request to load or unload one model.</summary>
/// <remarks>
/// The shape follows llama-server's router mode, which is the only upstream convention that exists:
/// OpenAI's own model surface is read-only, and ollama has no route for this at all — its documented
/// answer is a chat request carrying <c>keep_alive: 0</c> and an empty prompt.
/// </remarks>
public sealed class ModelOperationRequestDto
{
    /// <summary>The model reference to act on.</summary>
    [JsonPropertyName("model")]
    public string? Model { get; set; }
}

/// <summary>What a load or unload did.</summary>
/// <remarks>
/// Reports what happened rather than only that nothing threw. Unloading something that was not
/// resident is a success with <c>unloaded: false</c> — the caller asked for the memory to be free,
/// and it is.
/// </remarks>
public sealed class ModelOperationDto
{
    /// <summary>The model that was acted on.</summary>
    [JsonPropertyName("model")]
    public string Model { get; set; } = string.Empty;

    /// <summary>Whether a worker is now resident for it.</summary>
    [JsonPropertyName("loaded")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public bool? Loaded { get; set; }

    /// <summary>Whether a resident worker was unloaded.</summary>
    [JsonPropertyName("unloaded")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public bool? Unloaded { get; set; }
}
