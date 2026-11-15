// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Core;

namespace Rodel.Inference.Tests;

/// <summary>
/// Where a registry is reached, and what decided it.
/// </summary>
/// <remarks>
/// For a large part of this project's audience the public hub is unreachable and a mirror is the
/// only way to pull anything, so this is not a preference setting — it decides whether the tool
/// works at all. The precedence is asserted the way <c>StorePaths</c>' is, including the ordered
/// pair that the one precedence defect in this repository lived in.
/// </remarks>
[TestClass]
public sealed class RegistryEndpointsTests
{
    private const string Mirror = "https://hf-mirror.com";

    [TestMethod]
    public void HuggingFace_DefaultsToThePublicHub()
    {
        var resolved = RegistryEndpoints.HuggingFace(configuration: null, environment: _ => null);

        Assert.AreEqual(RegistryEndpoints.HuggingFaceDefault, resolved.Endpoint);
        Assert.AreEqual(PathOrigin.Default, resolved.Origin);
        Assert.IsTrue(resolved.IsDefault);
    }

    [TestMethod]
    public void HuggingFace_ReadsTheVariableHuggingFaceHubItselfReads()
    {
        // Not a name this project invented — it is what huggingface_hub reads, so it is already set
        // on the machines that need it. Asserted through the resolution rather than by comparing the
        // constant with itself: what matters is that this exact name is the one consulted.
        var resolved = RegistryEndpoints.HuggingFace(
            configuration: null,
            environment: name => name == "HF_ENDPOINT" ? Mirror : null);

        Assert.AreEqual(new Uri(Mirror + "/"), resolved.Endpoint);
        Assert.AreEqual(PathOrigin.Environment, resolved.Origin);
        Assert.AreEqual("HF_ENDPOINT", resolved.Source);
        Assert.AreEqual("HF_ENDPOINT", RegistryEndpoints.HuggingFaceVariable.ToUpperInvariant());
    }

    [TestMethod]
    public void HuggingFace_ReadsTheConfigurationFileWhenNoVariableIsSet()
    {
        // The file is what survives a service context: a daemon runs as another account and never
        // sees a variable exported into somebody's shell.
        var resolved = RegistryEndpoints.HuggingFace(
            new StoreConfiguration { HuggingFaceEndpoint = Mirror },
            environment: _ => null);

        Assert.AreEqual(new Uri(Mirror + "/"), resolved.Endpoint);
        Assert.AreEqual(PathOrigin.ConfigurationFile, resolved.Origin);
    }

    [TestMethod]
    public void HuggingFace_PrefersTheVariableOverTheConfigurationFile()
    {
        var resolved = RegistryEndpoints.HuggingFace(
            new StoreConfiguration { HuggingFaceEndpoint = "https://from-file.example" },
            name => name == "HF_ENDPOINT" ? "https://from-env.example" : null);

        Assert.AreEqual(new Uri("https://from-env.example/"), resolved.Endpoint);
        Assert.AreEqual(PathOrigin.Environment, resolved.Origin);
    }

    [TestMethod]
    public void HuggingFace_PrefersTheConfigurationFileOverTheDefault()
    {
        // The other ordered pair. Testing only adjacent layers is what left the storage defect
        // unproven.
        var resolved = RegistryEndpoints.HuggingFace(
            new StoreConfiguration { HuggingFaceEndpoint = Mirror },
            environment: _ => null);

        Assert.AreNotEqual(RegistryEndpoints.HuggingFaceDefault, resolved.Endpoint);
        Assert.AreEqual(PathOrigin.ConfigurationFile, resolved.Origin);
    }

    [TestMethod]
    public void HuggingFace_PrefersTheVariableOverTheDefault()
    {
        var resolved = RegistryEndpoints.HuggingFace(
            configuration: null,
            name => name == "HF_ENDPOINT" ? Mirror : null);

        Assert.AreEqual(PathOrigin.Environment, resolved.Origin);
    }

    [TestMethod]
    public void HuggingFace_SkipsAnUnusableValueRatherThanFailing()
    {
        // Falls to the next layer instead of taking the tool down. A registry that cannot be
        // parsed is a configuration mistake, and refusing to start over it would be worse than
        // saying which endpoint is in effect.
        var resolved = RegistryEndpoints.HuggingFace(
            new StoreConfiguration { HuggingFaceEndpoint = Mirror },
            name => name == "HF_ENDPOINT" ? "not a url" : null);

        Assert.AreEqual(new Uri(Mirror + "/"), resolved.Endpoint);
        Assert.AreEqual(PathOrigin.ConfigurationFile, resolved.Origin);
    }

    [TestMethod]
    public void HuggingFace_NamesWhatDecidedItInEveryCase()
    {
        // "Nobody could tell which setting won" is the most reported configuration failure
        // upstream, so the origin travels with the value.
        foreach (var (configuration, environment, expected) in new (StoreConfiguration?, string?, string)[]
        {
            (null, null, "default"),
            (new StoreConfiguration { HuggingFaceEndpoint = Mirror }, null, "config.json"),
            (null, Mirror, "HF_ENDPOINT"),
        })
        {
            var resolved = RegistryEndpoints.HuggingFace(
                configuration,
                name => name == "HF_ENDPOINT" ? environment : null);

            Assert.AreEqual(expected, resolved.Source);
            Assert.IsTrue(resolved.ToString().Contains(expected, StringComparison.Ordinal));
        }
    }

    [TestMethod]
    public void TryParse_GivesTheEndpointATrailingSlash()
    {
        // Without it, combining a relative path resolves against the containing directory and
        // silently drops the prefix a mirror is served under.
        Assert.IsTrue(RegistryEndpoints.TryParse("https://mirror.example/hf", out var endpoint));
        Assert.AreEqual("https://mirror.example/hf/", endpoint.ToString());
        Assert.AreEqual("https://mirror.example/hf/api/models", new Uri(endpoint, "api/models").ToString());
    }

    [TestMethod]
    public void TryParse_AcceptsOnlyHttpAndHttps()
    {
        foreach (var rejected in new[] { null, string.Empty, "   ", "not a url", "ftp://mirror.example", "file:///c:/hf", "mirror.example" })
        {
            Assert.IsFalse(RegistryEndpoints.TryParse(rejected, out _), rejected ?? "(null)");
        }

        Assert.IsTrue(RegistryEndpoints.TryParse("http://mirror.example", out _));
        Assert.IsTrue(RegistryEndpoints.TryParse("  https://mirror.example  ", out _));
    }

    [TestMethod]
    public void Describe_ReportsLoopbackAsDirectWhateverTheEnvironmentSays()
    {
        // The daemon and its workers talk over loopback, and this build gives those clients no
        // proxy at all. The report has to say so from the same fact, not from DefaultProxy: with
        // HTTP_PROXY or ALL_PROXY set, DefaultProxy.IsBypassed("http://127.0.0.1") is false.
        var report = ProxyProbe.Describe(new Uri("http://127.0.0.1:11922/health"));

        Assert.IsNull(report.Proxy);
        Assert.AreEqual("loopback is never proxied", report.Source);
        Assert.IsTrue(report.ToString().StartsWith("direct", StringComparison.Ordinal));
    }

    [TestMethod]
    public void Describe_AlwaysSaysHowItDecided()
    {
        var report = ProxyProbe.Describe(new Uri("https://huggingface.co/"));

        Assert.IsFalse(string.IsNullOrWhiteSpace(report.Source));
    }
}
