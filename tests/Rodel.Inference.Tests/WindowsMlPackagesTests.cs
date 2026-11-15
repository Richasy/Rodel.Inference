// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Runtime.Onnx;
using System.Runtime.InteropServices;

namespace Rodel.Inference.Tests;

/// <summary>
/// Reading what a Windows ML package says it publishes.
/// </summary>
/// <remarks>
/// The manifests below are copied from packages Windows Update installed on an AMD Ryzen AI 9
/// HX 370. They matter because the alternative — recognising vendor libraries by name — would have
/// to be revised for every vendor, and because the structural alternative does not work: measured
/// on the same machine, "a package that declares this extension" matched exactly the three
/// execution provider packages, while "a package containing an ONNX Runtime" matched thirty-six,
/// including Teams, Photos and eleven copies of the Windows App SDK.
/// </remarks>
[TestClass]
public sealed class WindowsMlPackagesTests
{
    /// <summary>The AMD neural processor provider package, verbatim.</summary>
    private const string AmdNpuManifest = """
        <?xml version="1.0" encoding="utf-8"?>
        <Package xmlns="http://schemas.microsoft.com/appx/manifest/foundation/windows10" xmlns:uap10="http://schemas.microsoft.com/appx/manifest/uap/windows10/10" xmlns:uap17="http://schemas.microsoft.com/appx/manifest/uap/windows10/17" IgnorableNamespaces="uap10 uap17">
          <Identity Name="MicrosoftCorporationII.WinML.AMD.NPU.EP.1.8" Publisher="CN=Microsoft Corporation, O=Microsoft Corporation, L=Redmond, S=Washington, C=US" Version="1.8.68.0" ProcessorArchitecture="x64" />
          <Properties>
            <DisplayName>Windows ML Runtime AMD NPU Execution Provider 1.8</DisplayName>
            <uap10:PackageIntegrity>
              <uap10:Content Enforcement="on" />
            </uap10:PackageIntegrity>
          </Properties>
          <Extensions>
            <uap17:Extension Category="windows.packageExtension">
              <uap17:PackageExtension Name="com.microsoft.windowsmlruntime.executionprovider" Id="VitisAIEP" DisplayName="Windows ML Runtime AMD NPU Execution Provider" PublicFolder="ExecutionProvider" Description="An execution provider for Vitis AI hardware.">
                <uap17:Properties>
                  <ProviderName>VitisAIExecutionProvider</ProviderName>
                  <ProviderPath>onnxruntime_providers_vitisai.dll</ProviderPath>
                </uap17:Properties>
              </uap17:PackageExtension>
            </uap17:Extension>
            <uap17:Extension Category="windows.packageExtension">
              <uap17:PackageExtension Name="com.microsoft.windowsmlruntime.executionprovider.2" Id="VitisAIEP2" DisplayName="Windows ML Runtime AMD NPU Execution Provider 2" PublicFolder="ExecutionProvider" Description="An execution provider for Vitis AI hardware.">
                <uap17:Properties>
                  <ProviderName>VitisAIExecutionProvider</ProviderName>
                  <ProviderPath>onnxruntime_vitisai_ep.dll</ProviderPath>
                </uap17:Properties>
              </uap17:PackageExtension>
            </uap17:Extension>
            <uap17:Extension Category="windows.packageExtension">
              <uap17:PackageExtension Name="com.microsoft.windowsmlruntime.executionprovider.3" Id="RyzenAIEP" DisplayName="Windows ML Runtime AMD NPU RyzenAI Execution Provider" PublicFolder="ExecutionProvider" Description="An execution provider for RyzenAI hardware.">
                <uap17:Properties>
                  <ProviderName>RyzenAILightExecutionProvider</ProviderName>
                  <ProviderPath>onnxruntime_providers_ryzenai.dll</ProviderPath>
                </uap17:Properties>
              </uap17:PackageExtension>
            </uap17:Extension>
          </Extensions>
        </Package>
        """;

    /// <summary>The shared runtime package, verbatim. It declares no provider at all.</summary>
    private const string SharedRuntimeManifest = """
        <?xml version="1.0" encoding="utf-8"?>
        <Package xmlns="http://schemas.microsoft.com/appx/manifest/foundation/windows10" xmlns:uap10="http://schemas.microsoft.com/appx/manifest/uap/windows10/10" IgnorableNamespaces="uap10">
          <Identity Name="WindowsWorkload.WinMLShared.5.2" Publisher="CN=Microsoft Corporation, O=Microsoft Corporation, L=Redmond, S=Washington, C=US" Version="1.2607.837.0" ProcessorArchitecture="x64" />
          <Properties>
            <DisplayName>WinMLShared</DisplayName>
            <Framework>true</Framework>
            <uap10:PackageIntegrity>
              <uap10:Content Enforcement="on" />
            </uap10:PackageIntegrity>
          </Properties>
        </Package>
        """;

    [TestMethod]
    public void ParseManifest_ReadsEveryProviderThePackageDeclares()
    {
        var manifest = WindowsMlPackages.ParseManifest(AmdNpuManifest);

        Assert.IsNotNull(manifest);
        Assert.AreEqual("MicrosoftCorporationII.WinML.AMD.NPU.EP.1.8", manifest.Name);
        Assert.AreEqual("1.8.68.0", manifest.Version);
        Assert.AreEqual("x64", manifest.Architecture);
        Assert.AreEqual(3, manifest.Providers.Count);
    }

    [TestMethod]
    public void ParseManifest_KeepsTwoDeclarationsOfOneProviderApart()
    {
        // The declaration that matters most on this machine. Both name VitisAIExecutionProvider and
        // they point at different libraries - one of which ends the process when registered - so a
        // reader that keyed on the provider name would silently drop the distinction between a
        // library that works and one that is fatal.
        var manifest = WindowsMlPackages.ParseManifest(AmdNpuManifest);

        var vitis = manifest!.Providers
            .Where(p => p.ProviderName == "VitisAIExecutionProvider")
            .ToList();

        Assert.AreEqual(2, vitis.Count);
        CollectionAssert.AreEquivalent(new[] { "VitisAIEP", "VitisAIEP2" }, vitis.Select(p => p.Id).ToArray());
        CollectionAssert.AreEquivalent(
            new[] { "onnxruntime_providers_vitisai.dll", "onnxruntime_vitisai_ep.dll" },
            vitis.Select(p => p.LibraryFile).ToArray());
    }

    [TestMethod]
    public void ParseManifest_ReadsTheRyzenAiDeclarationTheNeuralProcessorNeeds()
    {
        var manifest = WindowsMlPackages.ParseManifest(AmdNpuManifest);
        var ryzen = manifest!.Providers.Single(p => p.Id == "RyzenAIEP");

        Assert.AreEqual("RyzenAILightExecutionProvider", ryzen.ProviderName);
        Assert.AreEqual("onnxruntime_providers_ryzenai.dll", ryzen.LibraryFile);
        Assert.AreEqual("ExecutionProvider", ryzen.PublicFolder);
    }

    [TestMethod]
    public void ParseManifest_IgnoresTheNamespaceVersion()
    {
        // The extension lives in a versioned namespace, uap17 today. Upstream increments those as
        // the schema grows, and binding to one would make this quietly stop finding providers on a
        // newer Windows while still appearing to work.
        var future = AmdNpuManifest
            .Replace("uap17", "uap23", StringComparison.Ordinal)
            .Replace("windows10/17", "windows10/23", StringComparison.Ordinal);

        var manifest = WindowsMlPackages.ParseManifest(future);

        Assert.AreEqual(3, manifest!.Providers.Count);
    }

    [TestMethod]
    public void ParseManifest_ReportsTheSharedRuntimeWhichDeclaresNoProvider()
    {
        var manifest = WindowsMlPackages.ParseManifest(SharedRuntimeManifest);

        Assert.IsNotNull(manifest);
        Assert.AreEqual(0, manifest.Providers.Count);
        Assert.IsTrue(WindowsMlPackages.IsSharedRuntime(manifest));
    }

    [TestMethod]
    public void IsSharedRuntime_IsFalseForAProviderPackage()
    {
        var manifest = WindowsMlPackages.ParseManifest(AmdNpuManifest);

        Assert.IsFalse(WindowsMlPackages.IsSharedRuntime(manifest!));
    }

    [TestMethod]
    public void MatchesArchitecture_RejectsAPackageThisProcessCannotLoad()
    {
        // An x64 process on an ARM64 machine runs under emulation and can load only x64 libraries,
        // so the arm64 package driving that machine's neural processor is present and unreachable.
        // Without this it would be attempted and reported as a registration failure explaining
        // nothing.
        var manifest = WindowsMlPackages.ParseManifest(AmdNpuManifest);

        Assert.IsTrue(WindowsMlPackages.MatchesArchitecture(manifest!, Architecture.X64));
        Assert.IsFalse(WindowsMlPackages.MatchesArchitecture(manifest!, Architecture.Arm64));
        Assert.IsFalse(WindowsMlPackages.MatchesArchitecture(manifest!, Architecture.X86));
    }

    [TestMethod]
    public void MatchesArchitecture_AcceptsANeutralPackageAnywhere()
    {
        var neutral = WindowsMlPackages.ParseManifest(
            AmdNpuManifest.Replace("ProcessorArchitecture=\"x64\"", "ProcessorArchitecture=\"neutral\"", StringComparison.Ordinal));

        Assert.IsTrue(WindowsMlPackages.MatchesArchitecture(neutral!, Architecture.Arm64));
    }

    [TestMethod]
    public void ParseManifest_RefusesWhatIsNotAPackageManifest()
    {
        // Every installed package's manifest is read, and not all of them parse. A malformed or
        // unrelated file is skipped rather than throwing, because one bad package on a machine must
        // not cost the capture the providers on the rest of it.
        Assert.IsNull(WindowsMlPackages.ParseManifest("not xml at all"));
        Assert.IsNull(WindowsMlPackages.ParseManifest("<Other/>"));
        Assert.IsNull(WindowsMlPackages.ParseManifest("<Package/>"));
        Assert.IsNull(WindowsMlPackages.ParseManifest(string.Empty));
    }

    [TestMethod]
    public void ParseManifest_SkipsAnExtensionMissingWhatItWouldBeRegisteredBy()
    {
        var incomplete = AmdNpuManifest.Replace(
            "<ProviderPath>onnxruntime_providers_ryzenai.dll</ProviderPath>",
            string.Empty,
            StringComparison.Ordinal);

        var manifest = WindowsMlPackages.ParseManifest(incomplete);

        Assert.AreEqual(2, manifest!.Providers.Count);
        Assert.IsFalse(manifest.Providers.Any(p => p.Id == "RyzenAIEP"));
    }

    [TestMethod]
    public void ParseManifest_ReadsAProviderFromEitherDeliveryChannel()
    {
        // Two package families deliver execution providers, and both must be read. Windows delivers
        // Intel's through the catalog as MicrosoftCorporationII.WinML.Intel.OpenVINO.EP.1.8 *and*
        // through hardware vendors as WindowsWorkload.EP.Intel.OpenVINO.1.8, so anything filtering
        // on the first prefix finds an Intel neural processor on some machines and not others.
        // This machine already carries one of each family for AMD, which is why the scan filters no
        // names at all - it reads every installed package and lets each manifest declare itself.
        foreach (var (name, provider, library) in new[]
        {
            ("MicrosoftCorporationII.WinML.Intel.OpenVINO.EP.1.8", "OpenVINOExecutionProvider", "onnxruntime_providers_openvino_plugin.dll"),
            ("WindowsWorkload.EP.Intel.OpenVINO.1.8", "OpenVINOExecutionProvider", "onnxruntime_providers_openvino_plugin.dll"),
            ("MicrosoftCorporationII.WinML.Qualcomm.QNN.EP.1.8", "QNNExecutionProvider", "onnxruntime_providers_qnn.dll"),
        })
        {
            var manifest = WindowsMlPackages.ParseManifest(
                AmdNpuManifest
                    .Replace("MicrosoftCorporationII.WinML.AMD.NPU.EP.1.8", name, StringComparison.Ordinal)
                    .Replace("RyzenAILightExecutionProvider", provider, StringComparison.Ordinal)
                    .Replace("onnxruntime_providers_ryzenai.dll", library, StringComparison.Ordinal));

            Assert.IsNotNull(manifest, name);
            Assert.AreEqual(name, manifest.Name);
            Assert.IsFalse(WindowsMlPackages.IsSharedRuntime(manifest), name);

            var declared = manifest.Providers.Single(p => p.LibraryFile == library);
            Assert.AreEqual(provider, declared.ProviderName, name);
            Assert.AreEqual("ExecutionProvider", declared.PublicFolder, name);
        }
    }
}
