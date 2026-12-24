// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;

namespace Rodel.Inference;

internal readonly record struct EndpointProbeResult(bool Answered, string? Failure)
{
    public static EndpointProbeResult Available => new(true, null);

    public static EndpointProbeResult Absent => new(false, null);

    public static EndpointProbeResult Rejected(string failure) => new(false, failure);
}

/// <summary>
/// Decides whether an engine attaches to a service or hosts one, and can say why.
/// </summary>
/// <remarks>
/// <para>
/// Expressed as one ordered list of endpoint sources rather than as nested fallbacks. This file's
/// sibling, <see cref="StorePaths"/>, carries the scar: a setting passed in as another setting's
/// <em>fallback</em> silently ranked below every earlier tier while the documentation advertised the
/// opposite, and that was the only precedence defect this repository has had. A single list cannot
/// disagree with itself.
/// </para>
/// <para>
/// One rule covers failure, and it is the only rule: <b>an endpoint a caller stated must answer, and
/// an endpoint merely looked for need not.</b> Explicit sources therefore fail loudly and probed
/// sources fall through to hosting. Without the first half, a typo in a variable becomes an
/// application quietly holding a second copy of an 8B model; without the second half, the two-mode
/// promise does not exist.
/// </para>
/// <para>
/// Every input is a delegate so the whole decision can be asserted as data — no daemon, no sockets,
/// no hardware.
/// </para>
/// </remarks>
internal static class EngineResolution
{
    /// <summary>
    /// Picks the one endpoint worth trying.
    /// </summary>
    /// <param name="options">What the caller asked for.</param>
    /// <param name="registration">Where a running daemon said it could be reached, if it left a note.</param>
    /// <param name="environment">Environment lookup.</param>
    /// <returns>The endpoint and why it won, or a rejection describing an unusable setting.</returns>
    /// <remarks>
    /// Exactly one candidate is produced, and it is the only one tried. Walking further down the
    /// list after a failure would mean a stated endpoint could be silently replaced by a guessed
    /// one, which is the failure this ordering exists to prevent.
    /// </remarks>
    public static (ResolvedEndpoint? Endpoint, string? Rejection) ResolveEndpoint(
        InferenceEngineOptions options,
        Uri? registration,
        Func<string, string?> environment)
    {
        if (options.Endpoint is { } stated)
        {
            if (!stated.IsAbsoluteUri || stated.Scheme is not ("http" or "https") || stated.Host.Length == 0)
            {
                return (
                    null,
                    $"{nameof(InferenceEngineOptions)}.{nameof(InferenceEngineOptions.Endpoint)} is set to "
                    + $"'{stated}', which is not an absolute http or https endpoint.");
            }

            return (
                new ResolvedEndpoint(
                    DaemonEndpoint.Normalize(stated),
                    EndpointOrigin.CallerOptions,
                    $"{nameof(InferenceEngineOptions)}.{nameof(InferenceEngineOptions.Endpoint)}"),
                null);
        }

        var configured = environment(InferenceEngineOptions.EndpointVariable);
        if (!string.IsNullOrWhiteSpace(configured))
        {
            // Rejected rather than coerced. ollama warns and substitutes its default port when it
            // cannot parse one, which turns a typo into a client talking confidently to the wrong
            // place; the value actually written is more useful handed back to whoever wrote it.
            return DaemonEndpoint.TryParse(configured, out var parsed)
                ? (new ResolvedEndpoint(parsed, EndpointOrigin.Environment, InferenceEngineOptions.EndpointVariable), null)
                : (null, $"{InferenceEngineOptions.EndpointVariable} is set to '{configured.Trim()}', "
                    + "which is not an endpoint. Expected something like http://127.0.0.1:11922.");
        }

        if (registration is not null)
        {
            return (
                new ResolvedEndpoint(
                    DaemonEndpoint.Normalize(registration),
                    EndpointOrigin.DaemonRegistration,
                    "daemon.json"),
                null);
        }

        return (new ResolvedEndpoint(DaemonEndpoint.Default, EndpointOrigin.Default, "default"), null);
    }

    /// <summary>
    /// Resolves the mode, consulting the environment and the service only as far as it must.
    /// </summary>
    /// <param name="options">What the caller asked for.</param>
    /// <param name="environment">Environment lookup.</param>
    /// <param name="readRegistration">Reads the note a running daemon leaves behind.</param>
    /// <param name="probe">Asks an endpoint whether it is one of ours.</param>
    /// <param name="cancellationToken">Cancels the lookup.</param>
    /// <returns>The resolution, or the reason creation cannot proceed.</returns>
    public static async ValueTask<(ModeResolution? Resolution, string? Failure)> DecideAsync(
        InferenceEngineOptions options,
        Func<string, string?> environment,
        Func<CancellationToken, ValueTask<Uri?>> readRegistration,
        Func<ResolvedEndpoint, CancellationToken, ValueTask<EndpointProbeResult>> probe,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(options);
        ArgumentNullException.ThrowIfNull(environment);
        ArgumentNullException.ThrowIfNull(readRegistration);
        ArgumentNullException.ThrowIfNull(probe);

        // Asked for outright: nothing is looked at, and in particular no daemon is started. An
        // application that spawns a background service its user did not ask for is ollama #8783,
        // and hosting in-process is the answer to "no service", not a reason to create one.
        if (options.Mode is InferenceMode.Embedded)
        {
            return (
                new ModeResolution(
                    InferenceMode.Embedded,
                    null,
                    "hosting the engine in this process, because Embedded mode was requested."),
                null);
        }

        // Only read when it could still win: a stated endpoint outranks it, and touching the disk to
        // produce a value that is about to be discarded is work that can only fail.
        var registration = options.Endpoint is null
            && string.IsNullOrWhiteSpace(environment(InferenceEngineOptions.EndpointVariable))
                ? await readRegistration(cancellationToken).ConfigureAwait(false)
                : null;

        var (endpoint, rejection) = ResolveEndpoint(options, registration, environment);
        if (rejection is not null || endpoint is null)
        {
            return (null, rejection);
        }

        var probeResult = await probe(endpoint, cancellationToken).ConfigureAwait(false);
        if (probeResult.Failure is not null)
        {
            return (null, probeResult.Failure);
        }

        if (probeResult.Answered)
        {
            var attached = endpoint.ToString();
            return (
                new ModeResolution(
                    InferenceMode.Client,
                    endpoint,
                    $"attached to the service at {attached}."),
                null);
        }

        var target = endpoint.ToString();

        if (options.Mode is InferenceMode.Client)
        {
            return (null, $"Client mode was requested, but no Rodel.Inference service answered at "
                + $"{target}. Start one with: rin serve");
        }

        if (endpoint.IsExplicit)
        {
            return (null, $"No Rodel.Inference service answered at {target}. Start one with: "
                + "rin serve, or clear the setting to host the engine in this process.");
        }

        return (
            new ModeResolution(
                InferenceMode.Embedded,
                null,
                $"no service answered at {target}, so the engine is hosted in this process."),
            null);
    }
}
