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
