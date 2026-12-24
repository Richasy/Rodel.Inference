// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Microsoft.AspNetCore.Http;
using Rodel.Inference.Server;
using System.Text.Json;

namespace Rodel.Inference.Tests;

/// <summary>Exercises the production middleware boundary before any request body can reach a model operation.</summary>
[TestClass]
public sealed class RequestBoundaryTests
{
    [TestMethod]
    [DataRow("127.0.0.1:11922", "https://untrusted.example", "text/plain", null, 403)]
    [DataRow("127.0.0.1:11922", "null", "application/json", null, 403)]
    [DataRow("rebound.example:11922", null, "application/json", null, 403)]
    [DataRow("127.0.0.1:11922", null, "application/json", "cross-site", 403)]
    [DataRow("localhost:11922", "http://localhost:11923", "application/json", null, 403)]
    [DataRow("localhost:11922", "http://localhost:11922/path", "application/json", null, 403)]
    [DataRow("localhost:11922", null, "text/plain", null, 415)]
    [DataRow("localhost:11922", null, null, null, 415)]
    [DataRow("localhost:11922", "http://localhost:11922", "application/json; charset=utf-8", null, 200)]
    [DataRow("127.0.0.1:11922", null, "application/json", null, 200)]
    [DataRow("[::1]:11922", "http://[::1]:11922", "application/vnd.test+json", null, 200)]
    public async Task BrowserBoundary_RejectsBeforeBodyParsingAndPreservesNativeClients(string host, string? origin, string? contentType, string? fetchSite, int status)
    {
        using var input = new MemoryStream("{\"model\":\"untrusted\"}"u8.ToArray());
        using var output = new MemoryStream();
        var http = new DefaultHttpContext();
        http.Request.Method = "POST";
        http.Request.Scheme = "http";
        http.Request.Host = HostString.FromUriComponent(host);
        http.Request.Path = "/models/load";
        http.Request.Body = input;
        http.Request.ContentType = contentType;
        if (origin is not null) http.Request.Headers.Origin = origin;
        if (fetchSite is not null) http.Request.Headers["Sec-Fetch-Site"] = fetchSite;
        http.Response.Body = output;
        var reachedHandler = false;
        await ControlPlane.GuardRequestAsync(http, _ => { reachedHandler = true; return Task.CompletedTask; }, true, null);
        Assert.AreEqual(status, http.Response.StatusCode);
        Assert.AreEqual(status == 200, reachedHandler);
        Assert.AreEqual(0, input.Position, "The security middleware must not parse an untrusted body.");
        if (status != 200)
        {
            using var error = JsonDocument.Parse(output.ToArray());
            Assert.IsTrue(error.RootElement.TryGetProperty("error", out _));
        }
    }

    /// <summary>Remote API names remain usable with a key; browser origins and both SDK auth spellings keep their own checks.</summary>
    [TestMethod]
    public async Task ExposedListener_StillRequiresCredentialsAndRejectsCrossOriginEvenWithAKey()
    {
        foreach (var header in new[] { "Authorization", "x-api-key" })
        {
            using var output = new MemoryStream();
            var http = new DefaultHttpContext();
            http.Request.Scheme = "http";
            http.Request.Host = new HostString("inference.example", 11922);
            http.Request.Path = "/v1/messages";
            http.Response.Body = output;
            var reached = false;
            RequestDelegate next = _ => { reached = true; return Task.CompletedTask; };
            await ControlPlane.GuardRequestAsync(http, next, false, "fixture-key");
            Assert.AreEqual(401, http.Response.StatusCode);
            Assert.IsFalse(reached);
            http.Request.Headers[header] = header == "Authorization" ? "Bearer fixture-key" : "fixture-key";
            http.Response.StatusCode = 200;
            await ControlPlane.GuardRequestAsync(http, next, false, "fixture-key");
            Assert.IsTrue(reached);
            reached = false;
            http.Request.Headers.Origin = "https://untrusted.example";
            await ControlPlane.GuardRequestAsync(http, next, false, "fixture-key");
            Assert.AreEqual(403, http.Response.StatusCode);
            Assert.IsFalse(reached);
        }
    }
}
