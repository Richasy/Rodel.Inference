// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;
using Spectre.Console;
using System.Globalization;
using System.Net;

namespace Rodel.Inference.Server;

/// <summary>
/// Runs the control plane in the foreground.
/// </summary>
/// <remarks>
/// One daemon holds one scheduler, which is what makes a model loaded by one client still loaded
/// for the next. Running the same models through <c>rin run</c> instead gives each invocation its
/// own scheduler and its own worker, so nothing is shared.
/// </remarks>
internal static class ServeCommand
{
    internal static readonly string[] EndpointDescriptions =
    [
        "POST /v1/chat/completions   OpenAI chat, streaming and complete",
        "POST /v1/responses          OpenAI responses, streaming and complete",
        "POST /v1/messages           Anthropic messages, streaming and complete",
        "POST /v1/embeddings         OpenAI embeddings, float or base64",
        "POST /v1/audio/speech       OpenAI text-to-speech, complete WAV",
        "POST /v1/rerank             cross-encoder reranking, Jina or TEI",
        "GET  /v1/models             models in the store",
        "GET  /v1/models/{id}        one model",
        "POST /models/load           load a model before it is asked for",
        "POST /models/unload         give its memory back now",
        "GET  /ps                    what is loaded right now",
        "GET  /health                who is listening, and readiness",
    ];

    public static async Task<int> ExecuteAsync(
        string? host,
        int port,
        string? apiKey,
        string? modelsDirectory,
        string? runtimesDirectory,
        CancellationToken cancellationToken)
    {
        var reporter = new ConsoleReporter(Console.Out, !Console.IsOutputRedirected);

        if (!TryParseAddress(host, out var address))
        {
            reporter.Failure($"'{host}' is not an IP address to bind.");
            reporter.Detail("use 127.0.0.1 for this machine only, or 0.0.0.0 for every interface");
            return 2;
        }

        var options = new ControlPlaneOptions(address, port, apiKey);

        // A daemon reachable from the network with no token is an open inference endpoint on
        // whatever the machine can see. Refusing is the only answer that cannot be missed; a
        // warning in a log scrolls past.
        if (options.IsExposed && options.ApiKey is not { Length: > 0 })
        {
            reporter.Failure("refusing to listen beyond this machine without an API key.");
            reporter.Detail($"binding {address} exposes every stored model to the network");
            reporter.Detail("pass --api-key <token>, or bind 127.0.0.1 instead");
            return 2;
        }

        using var context = await CommandContext
            .CreateAsync(modelsDirectory, runtimesDirectory, cancellationToken: cancellationToken)
            .ConfigureAwait(false);

        // Readable, not writable. The daemon serves what is already in the store and never pulls
        // into it, so writability is a different question — and demanding it breaks exactly the
        // least-privilege service account that was deliberately granted read and nothing more.
        if (StorePaths.CheckReadable(context.Paths.Models.Path) is { } problem)
        {
            reporter.Failure($"models directory is not usable: {problem}");
            reporter.Detail(context.Paths.Models.ToString());
            return 1;
        }

        // Printed the same way whether this is a terminal or a service. Behaviour that differs by
        // host is behaviour nobody can reproduce from the other side, and the banner costs a
        // service nothing but a few lines nothing reads.
        reporter.Section("Control plane");
        reporter.Detail($"listening on {options.Url}");
        reporter.Detail(options.ApiKey is { Length: > 0 } ? "api key required" : "no api key: this machine only");
        reporter.Detail($"models {context.Paths.Models}");

        Console.WriteLine();
        reporter.Section("Endpoints");
        foreach (var endpoint in EndpointDescriptions)
        {
            reporter.Detail(endpoint);
        }

        Console.WriteLine();

        try
        {
            return await ControlPlane.RunAsync(options, context, cancellationToken).ConfigureAwait(false);
        }
        catch (OperationCanceledException)
        {
            // Ctrl+C. The scheduler is disposed on the way out, which reaps every worker process
            // tree rather than leaving them holding device memory.
            Console.WriteLine();
            reporter.Detail("stopped");
            return 0;
        }
        catch (IOException failure)
        {
            reporter.Failure($"could not listen on {options.Url}: {failure.Message}");
            return 1;
        }
    }

    private static bool TryParseAddress(string? host, out IPAddress address)
    {
        if (host is not { Length: > 0 })
        {
            address = IPAddress.Loopback;
            return true;
        }

        return IPAddress.TryParse(host, out address!);
    }
}

/// <summary>Shows what the running daemon currently holds in memory.</summary>
internal static class PsCommand
{
    public static async Task<int> ExecuteAsync(string? host, int port, string? apiKey, CancellationToken cancellationToken)
    {
        var reporter = new ConsoleReporter(Console.Out, !Console.IsOutputRedirected);
        var baseAddress = host is { Length: > 0 } ? host : "127.0.0.1";
        var url = string.Create(CultureInfo.InvariantCulture, $"http://{baseAddress}:{port}/ps");

        using var client = LoopbackHttp.For(new Uri(url), TimeSpan.FromSeconds(10));
        if (apiKey is { Length: > 0 })
        {
            client.DefaultRequestHeaders.Authorization =
                new System.Net.Http.Headers.AuthenticationHeaderValue("Bearer", apiKey);
        }

        DaemonResidency? residency;
        try
        {
            using var response = await client.GetAsync(new Uri(url), cancellationToken).ConfigureAwait(false);
            if (!response.IsSuccessStatusCode)
            {
                reporter.Failure($"the daemon answered {(int)response.StatusCode}.");
                return 1;
            }

            var stream = await response.Content.ReadAsStreamAsync(cancellationToken).ConfigureAwait(false);
            await using (stream.ConfigureAwait(false))
            {
                residency = await System.Text.Json.JsonSerializer
                    .DeserializeAsync(stream, DaemonJson.Residency, cancellationToken)
                    .ConfigureAwait(false);
            }
        }
        catch (HttpRequestException)
        {
            reporter.Failure($"no daemon is listening on {baseAddress}:{port}.");
            reporter.Rich("start one with  [blue]rin serve[/]");
            return 1;
        }

        reporter.Blank();
        if (residency is not { Models.Count: > 0 })
        {
            reporter.Section("Loaded", "nothing");
            reporter.Blank();
            return 0;
        }

        var held = residency.Models.Sum(m => (long)m.DeviceMemoryBytes.Values.Aggregate(0UL, (s, b) => s + b));
        reporter.Section("Loaded", $"{residency.Models.Count} model(s) {reporter.Glyphs.Separator} "
            + $"{ConsoleReporter.Format(held)} on device");

        var rows = new List<ConsoleRow>();
        foreach (var model in residency.Models)
        {
            var device = model.DeviceMemoryBytes.Values.Aggregate(0UL, (sum, bytes) => sum + bytes);

            // A model that is answering right now is the one thing a reader is scanning for, so it
            // is the only row that carries a colour of its own.
            var state = model.ActiveRequests > 0
                ? $"[green]{model.ActiveRequests} request(s) in flight[/]"
                : $"[grey]idle since {model.LastUsed.ToLocalTime():HH:mm:ss}[/]";

            rows.Add(ConsoleRow.Of(
                ConsoleCell.Left(Markup.Escape(model.Model)),
                ConsoleCell.Right(ConsoleReporter.Format((long)device)),
                ConsoleCell.Left(state)));

            rows.Add(ConsoleRow.Of(
                ConsoleCell.Left($"[grey]ctx {model.ContextLength?.ToString(CultureInfo.InvariantCulture) ?? "backend default"}"
                    + $" {reporter.Glyphs.Separator} keep-alive {Describe(model.KeepAliveSeconds)}[/]"),
                ConsoleCell.Right(string.Empty),
                ConsoleCell.Left(string.Empty)));
        }

        reporter.Columns(rows);
        reporter.Blank();
        return 0;
    }

    private static string Describe(double seconds) => seconds switch
    {
        < 0 => "until evicted",
        0 => "none",
        _ => TimeSpan.FromSeconds(seconds).ToString("g", CultureInfo.InvariantCulture),
    };
}
