// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Net;
using System.Text;

namespace Rodel.Inference.Tests;

/// <summary>
/// Serves canned responses keyed by a substring of the request address.
/// </summary>
/// <remarks>
/// The registry adapters are HTTP translation layers, so their tests must assert the translation,
/// not the network. Payloads here are trimmed captures of real responses so the shapes the parsers
/// depend on are the shapes the registries actually return.
/// </remarks>
internal sealed class StubHttpMessageHandler : HttpMessageHandler
{
    private readonly List<(string Match, HttpStatusCode Status, string Body)> _routes = [];

    public List<HttpRequestMessage> Requests { get; } = [];

    public StubHttpMessageHandler Map(string match, string body, HttpStatusCode status = HttpStatusCode.OK)
    {
        _routes.Add((match, status, body));
        return this;
    }

    public HttpClient CreateClient() => new(this, disposeHandler: false);

    protected override Task<HttpResponseMessage> SendAsync(
        HttpRequestMessage request,
        CancellationToken cancellationToken)
    {
        Requests.Add(request);

        var uri = request.RequestUri!.ToString();

        // First registered match wins. Longest-match routing looks tidier but is wrong here: a
        // tree or file-listing address contains the model address as a prefix, so the broader
        // route would shadow the specific one and hand back the wrong payload.
        var route = _routes
            .Where(r => uri.Contains(r.Match, StringComparison.Ordinal))
            .Select(r => (r.Status, r.Body))
            .FirstOrDefault();

        if (route.Body is null)
        {
            return Task.FromResult(new HttpResponseMessage(HttpStatusCode.NotFound)
            {
                Content = new StringContent("{}", Encoding.UTF8, "application/json"),
            });
        }

        return Task.FromResult(new HttpResponseMessage(route.Status)
        {
            Content = new StringContent(route.Body, Encoding.UTF8, "application/json"),
        });
    }
}

/// <summary>Trimmed captures of real registry responses, taken on 2026-07-25.</summary>
internal static class RegistryFixtures
{
    /// <summary>
    /// The digest of <c>Qwen3.6-27B-IQ4_NL.gguf</c>, observed identically on both registries.
    /// </summary>
    public const string Iq4NlSha256 = "239658ade790aa63812407ad91f6365d845e689009f70d302a59d65e9eec584e";

    /// <summary>The size of that file in bytes, also identical on both registries.</summary>
    public const long Iq4NlSize = 16071772384L;

    public const string HuggingFaceQuantizedModel = """
    {
      "id": "unsloth/Qwen3.6-27B-GGUF",
      "sha": "35d986509c6f1379e57ac27e9edaf2b10343d080",
      "downloads": 772850,
      "tags": ["unsloth", "qwen", "imatrix",
               "base_model:Qwen/Qwen3.6-27B",
               "base_model:quantized:Qwen/Qwen3.6-27B"],
      "cardData": { "base_model": "Qwen/Qwen3.6-27B", "license": "apache-2.0" }
    }
    """;

    public const string HuggingFaceTree = """
    [
      { "type": "file", "path": "README.md", "size": 4096 },
      { "type": "directory", "path": "BF16" },
      { "type": "file", "path": "mmproj-F16.gguf", "size": 135,
        "lfs": { "oid": "EACF610D1EE4BD5ED0197A0777DD8F4FCEB8EEFA27009067C7D496CB68FBDE45", "size": 928055296 } },
      { "type": "file", "path": "Qwen3.6-27B-IQ4_NL.gguf", "size": 135,
        "lfs": { "oid": "239658ade790aa63812407ad91f6365d845e689009f70d302a59d65e9eec584e", "size": 16071772384 } }
    ]
    """;

    /// <summary>A repository whose base is itself derived; must be rejected as non-terminal.</summary>
    public const string HuggingFaceDerivedModel = """
    {
      "id": "bottlecapai/ThinkingCap-Qwen3.6-27B-GGUF",
      "sha": "aaaa1111",
      "downloads": 362867,
      "tags": ["base_model:quantized:bottlecapai/ThinkingCap-Qwen3.6-27B"],
      "cardData": { "base_model": "bottlecapai/ThinkingCap-Qwen3.6-27B" }
    }
    """;

    /// <summary>A merge, which declares several bases.</summary>
    public const string HuggingFaceMergeModel = """
    {
      "id": "DavidAU/Qwen3.6-27B-Fable-Fusion-711",
      "sha": "bbbb2222",
      "downloads": 407421,
      "tags": ["fine tune", "multi-state-merge"],
      "cardData": { "base_model": ["Qwen/Qwen3.6-27B", "someone/other-model"] }
    }
    """;

    /// <summary>A fine-tune, distinguished from a quantization only by the relation segment.</summary>
    public const string HuggingFaceFineTuneModel = """
    {
      "id": "someone/Qwen3.6-27B-tuned",
      "sha": "cccc3333",
      "downloads": 100,
      "tags": ["base_model:finetune:Qwen/Qwen3.6-27B"],
      "cardData": { "base_model": "Qwen/Qwen3.6-27B" }
    }
    """;

    public const string ModelScopeQuantizedModel = """
    {
      "Code": 200,
      "Data": {
        "Name": "Qwen3.6-27B-GGUF",
        "Path": "unsloth",
        "BaseModel": "Qwen/Qwen3.6-27B",
        "BaseModelRelation": "quantized",
        "License": "apache-2.0",
        "Downloads": 44295
      }
    }
    """;

    public const string ModelScopeFiles = """
    {
      "Code": 200,
      "Data": {
        "Files": [
          { "Name": "README.md", "Path": "README.md", "Size": 4096, "Sha256": "", "Type": "blob",
            "Revision": "35d986509c6f1379e57ac27e9edaf2b10343d080" },
          { "Name": "mmproj-F16.gguf", "Path": "mmproj-F16.gguf", "Size": 928055296,
            "Sha256": "eacf610d1ee4bd5ed0197a0777dd8f4fceb8eefa27009067c7d496cb68fbde45", "Type": "blob",
            "Revision": "35d986509c6f1379e57ac27e9edaf2b10343d080" },
          { "Name": "Qwen3.6-27B-IQ4_NL.gguf", "Path": "Qwen3.6-27B-IQ4_NL.gguf", "Size": 16071772384,
            "Sha256": "239658ade790aa63812407ad91f6365d845e689009f70d302a59d65e9eec584e", "Type": "blob",
            "Revision": "35d986509c6f1379e57ac27e9edaf2b10343d080" }
        ]
      }
    }
    """;

    public const string ModelScopeTerminalModel = """
    {
      "Code": 200,
      "Data": { "Name": "Qwen3.6-27B", "Path": "Qwen", "BaseModel": "", "License": "apache-2.0",
                "Downloads": 1068715 }
    }
    """;

    public const string ModelScopeSearch = """
    {
      "Code": 200,
      "Data": {
        "TotalCount": 14,
        "Models": [
          { "Path": "unsloth", "Name": "Qwen3.6-27B-GGUF", "Downloads": 44295 },
          { "Path": "lmstudio-community", "Name": "Qwen3.6-27B-GGUF", "Downloads": 3096 },
          { "Path": "bottlecapai", "Name": "ThinkingCap-Qwen3.6-27B-GGUF", "Downloads": 453 }
        ]
      }
    }
    """;

    /// <summary>A record that declares a base without saying how it relates to it.</summary>
    public const string ModelScopeUndeclaredRelation = """
    {
      "Code": 200,
      "Data": { "Name": "Whatever-GGUF", "Path": "someone", "BaseModel": "Qwen/Qwen3.6-27B",
                "License": "apache-2.0", "Downloads": 12 }
    }
    """;

    /// <summary>
    /// The listing endpoint, which answers with <c>BaseModel</c> as an array where the single-model
    /// endpoint answers with a string. Read from the live API.
    /// </summary>
    public const string ModelScopeListing = """
    {
      "Code": 200,
      "Data": {
        "TotalCount": 1,
        "Models": [
          { "Path": "unsloth", "Name": "Qwen3.6-27B-GGUF", "Downloads": 44295,
            "BaseModel": ["Qwen/Qwen3.6-27B"], "BaseModelRelation": "quantized",
            "License": "apache-2.0" }
        ]
      }
    }
    """;
}
