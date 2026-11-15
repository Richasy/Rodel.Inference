// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Text.Json;
using System.Text.Json.Serialization;
using System.Text.Json.Serialization.Metadata;

namespace Rodel.Inference.Core;

/// <summary>
/// What a daemon answers with when a client asks who is listening.
/// </summary>
/// <remarks>
/// A status code alone cannot answer the question that matters. Any process may hold the port and
/// return <c>200</c>, and a client that accepts that has attached to a stranger; a client that
/// rejects a live daemon hosts a second engine and loads the model twice. Foundry Local
/// <a href="https://github.com/microsoft/Foundry-Local/issues/146">#146</a> is the stale half of
/// this — a stop that left the process alive holding the port — and ollama's handshake is a bare
/// <c>HEAD /</c> with nothing to identify it. Naming the service in the body costs one field and
/// makes the question answerable.
/// </remarks>
public sealed record DaemonIdentity
{
    /// <summary>The service name, which a client compares against <see cref="DaemonEndpoint.ServiceName"/>.</summary>
    [JsonPropertyName("service")]
    public string Service { get; init; } = DaemonEndpoint.ServiceName;

    /// <summary>The daemon's version, for diagnosis only.</summary>
    /// <remarks>
    /// Reported, never negotiated. A version check that refuses to talk is a second way for a
    /// correctly configured machine to end up with two engines running.
    /// </remarks>
    [JsonPropertyName("version")]
    public string? Version { get; init; }

    /// <summary>
    /// The accelerators this daemon can actually see, or null while it has not been able to ask.
    /// </summary>
    /// <remarks>
    /// An empty list and a null mean different things, and the difference matters: empty is "asked,
    /// and there are none", which is the answer a user needs when inference is unexpectedly slow.
    /// A daemon hosted by the Windows Service Control Manager runs in session 0, and whether an
    /// accelerator is reachable from there is the reason comparable products avoid running as a
    /// service at all — so it is measured at run time and published rather than assumed.
    /// </remarks>
    [JsonPropertyName("accelerators")]
    public IReadOnlyList<string>? Accelerators { get; init; }

    /// <summary>
    /// The wire protocols this daemon serves, or null for a build that predates the field.
    /// </summary>
    /// <remarks>
    /// The version alone does not answer the question a client actually has, which is whether this
    /// daemon can serve the protocol the client speaks. Once the daemon offers more than one
    /// surface, the alternative is probing a route and reading a 404 as a capability answer — which
    /// it is not, since a 404 is also what a misconfigured reverse proxy returns.
    /// </remarks>
    [JsonPropertyName("protocols")]
    public IReadOnlyList<string>? Protocols { get; init; }

    /// <summary>Whether this identity is the service a client was looking for.</summary>
    [JsonIgnore]
    public bool IsRodelInference =>
        string.Equals(Service, DaemonEndpoint.ServiceName, StringComparison.Ordinal);
}

/// <summary>The contents of the discovery file a running daemon leaves behind.</summary>
internal sealed record DaemonRegistrationFile
{
    [JsonPropertyName("endpoint")]
    public string? Endpoint { get; init; }
}

[JsonSourceGenerationOptions(WriteIndented = true)]
[JsonSerializable(typeof(DaemonIdentity))]
[JsonSerializable(typeof(DaemonResidency))]
[JsonSerializable(typeof(DaemonRegistrationFile))]
[JsonSerializable(typeof(ModelOperationRequestDto))]
[JsonSerializable(typeof(ModelOperationDto))]
internal sealed partial class DaemonJsonContext : JsonSerializerContext;

/// <summary>Serialization metadata for the daemon handshake.</summary>
/// <remarks>
/// A separate type rather than static members on the context: members declared in the context's own
/// partial initialize before the generated <c>Default</c> does, and reading it there throws a
/// <see cref="TypeInitializationException"/> that reads like a serializer fault.
/// <para>
/// Exposed so the daemon and its clients serialize and parse the same shape from the same metadata.
/// Two hand-written copies of a handshake are two things that can drift, and the whole point of the
/// handshake is that both sides agree.
/// </para>
/// <para>
/// Written with the relaxed encoder, like every other frame this project puts on the wire. The
/// default escapes any non-ASCII character as <c>\uXXXX</c>, and it renders the <c>+</c> in a build
/// version as <c>\u002B</c> — valid, but not what anything else writes.
/// </para>
/// </remarks>
public static class DaemonJson
{
    private static readonly JsonSerializerOptions RelaxedOptions = BuildRelaxed();

    /// <summary>Metadata for the identity a daemon reports from its health endpoint.</summary>
    public static JsonTypeInfo<DaemonIdentity> Identity { get; } =
        (JsonTypeInfo<DaemonIdentity>)RelaxedOptions.GetTypeInfo(typeof(DaemonIdentity));

    /// <summary>Metadata for what a daemon reports it is holding.</summary>
    public static JsonTypeInfo<DaemonResidency> Residency { get; } =
        (JsonTypeInfo<DaemonResidency>)RelaxedOptions.GetTypeInfo(typeof(DaemonResidency));

    /// <summary>Metadata for a load or unload request.</summary>
    public static JsonTypeInfo<ModelOperationRequestDto> ModelOperationRequest { get; } =
        (JsonTypeInfo<ModelOperationRequestDto>)RelaxedOptions.GetTypeInfo(typeof(ModelOperationRequestDto));

    /// <summary>Metadata for the result of a load or unload.</summary>
    public static JsonTypeInfo<ModelOperationDto> ModelOperation { get; } =
        (JsonTypeInfo<ModelOperationDto>)RelaxedOptions.GetTypeInfo(typeof(ModelOperationDto));

    private static JsonSerializerOptions BuildRelaxed()
    {
        var options = new JsonSerializerOptions(DaemonJsonContext.Default.Options)
        {
            Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
        };

        options.MakeReadOnly();
        return options;
    }
}

/// <summary>
/// The note a running daemon leaves so a client can find it.
/// </summary>
/// <remarks>
/// <para>
/// A fixed default port is not enough on its own. The moment somebody runs
/// <c>rin serve --port 9999</c>, every client still looking at 11922 concludes that nothing is
/// running — and here that conclusion is expensive, because it means hosting a second engine and
/// holding a second copy of the weights. Foundry Local reaches the same wall from the other side:
/// it picks a fresh port per run, which breaks clients that recorded the old one
/// (<a href="https://github.com/microsoft/Foundry-Local/issues/317">#317</a>), and its
/// <c>--port</c> was not honoured at all in
/// <a href="https://github.com/microsoft/Foundry-Local/issues/13">#13</a>.
/// </para>
/// <para>
/// The file records only where to connect. It deliberately carries no process id, no start time and
/// no lock: none of them would be consulted, because the handshake in
/// <see cref="DaemonIdentity"/> already answers "is it alive and is it ours" better than any of them
/// could. That also removes the need for a rule about cleaning up a stale file — a file left behind
/// by a daemon that died simply fails the handshake and is ignored.
/// </para>
/// </remarks>
public static class DaemonRegistration
{
    /// <summary>Where the discovery file is written.</summary>
    /// <remarks>
    /// <para>
    /// Machine-wide rather than per-user, because the daemon and its clients are not necessarily the
    /// same account. A service logs on as <c>LocalService</c>, whose <c>%LOCALAPPDATA%</c> is inside
    /// <c>C:\Windows\ServiceProfiles</c> — a note left there is invisible to every application that
    /// would want to read it, which would make an installed service undiscoverable by the very
    /// clients it exists to serve.
    /// </para>
    /// <para>
    /// Writing here can fail for an unprivileged process, and that is tolerated: a client that finds
    /// no note falls back to the well-known port, which is where the daemon usually is anyway.
    /// </para>
    /// </remarks>
    public static string DefaultPath { get; } = Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.CommonApplicationData),
        "Rodel.Inference",
        "daemon.json");

    /// <summary>
    /// Records where this daemon can be reached.
    /// </summary>
    /// <param name="endpoint">A connectable endpoint, not a bind address.</param>
    /// <param name="path">The file to write; defaults to <see cref="DefaultPath"/>.</param>
    /// <param name="cancellationToken">Cancels the write.</param>
    /// <returns>Whether the file was written; a daemon still serves if it was not.</returns>
    public static async ValueTask<bool> WriteAsync(
        Uri endpoint,
        string? path = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(endpoint);

        path ??= DefaultPath;

        try
        {
            Directory.CreateDirectory(Path.GetDirectoryName(path)!);

            var temporary = path + ".tmp";
            var file = new FileStream(temporary, FileMode.Create, FileAccess.Write, FileShare.None);
            await using (file.ConfigureAwait(false))
            {
                await JsonSerializer.SerializeAsync(
                    file,
                    new DaemonRegistrationFile { Endpoint = endpoint.ToString() },
                    DaemonJsonContext.Default.DaemonRegistrationFile,
                    cancellationToken).ConfigureAwait(false);
            }

            File.Move(temporary, path, overwrite: true);
            return true;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            // Being unable to leave a note is not a reason to refuse to serve. Clients fall back to
            // the default endpoint, which is where this daemon usually is anyway.
            return false;
        }
    }

    /// <summary>
    /// Removes the note on the way out.
    /// </summary>
    /// <param name="path">The file to remove; defaults to <see cref="DefaultPath"/>.</param>
    public static void Delete(string? path = null)
    {
        try
        {
            File.Delete(path ?? DefaultPath);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            // A file that outlives its daemon costs one failed handshake, so this is not worth
            // failing a shutdown over.
        }
    }

    /// <summary>
    /// Reads where a daemon said it could be reached.
    /// </summary>
    /// <param name="path">The file to read; defaults to <see cref="DefaultPath"/>.</param>
    /// <param name="cancellationToken">Cancels the read.</param>
    /// <returns>The recorded endpoint, or null when there is no usable note.</returns>
    public static async ValueTask<Uri?> ReadAsync(
        string? path = null,
        CancellationToken cancellationToken = default)
    {
        path ??= DefaultPath;

        if (!File.Exists(path))
        {
            return null;
        }

        try
        {
            var file = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
            DaemonRegistrationFile? contents;
            await using (file.ConfigureAwait(false))
            {
                contents = await JsonSerializer.DeserializeAsync(
                    file,
                    DaemonJsonContext.Default.DaemonRegistrationFile,
                    cancellationToken).ConfigureAwait(false);
            }

            return DaemonEndpoint.TryParse(contents?.Endpoint, out var endpoint) ? endpoint : null;
        }
        catch (Exception ex) when (ex is JsonException or IOException or UnauthorizedAccessException)
        {
            return null;
        }
    }
}
