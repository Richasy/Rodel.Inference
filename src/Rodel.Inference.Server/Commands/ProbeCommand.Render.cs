// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Rodel.Inference.Runtime.Onnx;
using System.Globalization;

namespace Rodel.Inference.Server;

internal static partial class ProbeCommand
{
    private static void Render(OnnxProbe probe)
    {
        Console.WriteLine("ONNX Runtime");
        Console.WriteLine($"  Machine   {probe.Machine.OperatingSystem}");
        Console.WriteLine($"  Process   {probe.Machine.ProcessArchitecture} on {probe.Machine.OsArchitecture}, "
            + $"{probe.Machine.ProcessorCount} logical processors");

        Console.WriteLine("  Neural processors");
        if (probe.NeuralProcessors.Count == 0)
        {
            Console.WriteLine("    none installed");
        }
        else
        {
            foreach (var device in probe.NeuralProcessors)
            {
                Console.WriteLine($"    {device.Description} ({device.Vendor})");
                Console.WriteLine($"      driver {device.DriverVersion ?? "unknown"} ({device.DriverDate ?? "unknown date"}) from {device.Provider ?? "unknown"}");
            }
        }

        Console.WriteLine("  Runtime");
        if (probe.Runtime is null)
        {
            Console.WriteLine("    none loaded");
        }
        else
        {
            var origin = probe.Runtime.Source is OnnxRuntimeSource.WindowsMl
                ? $"delivered by Windows ({probe.Runtime.Package})"
                : "downloaded and verified";
            Console.WriteLine($"    ONNX Runtime {probe.Runtime.Version}, {origin}");
            Console.WriteLine($"    at {probe.Runtime.Directory}");
            Console.WriteLine(probe.Runtime.MaxIrVersion is { } ceiling
                ? $"    accepts models up to ONNX IR {ceiling}"
                : "    the ONNX IR version it accepts could not be established");
        }

        Console.WriteLine("  Payload");
        if (probe.Payload is null)
        {
            Console.WriteLine(probe.Runtime?.Source is OnnxRuntimeSource.WindowsMl
                ? "    none needed; Windows delivers the runtime"
                : "    not installed; run with --install to fetch one");
        }
        else
        {
            Console.WriteLine($"    ONNX Runtime {probe.Payload.Version} ({probe.Payload.Id})");
            Console.WriteLine($"    at {probe.Payload.Directory}");
            foreach (var asset in probe.Payload.Assets)
            {
                Console.WriteLine($"    verified  {asset.Digest ?? "unknown"}");
            }

            if (probe.Payload.Assets.Count == 0)
            {
                Console.WriteLine("    verified  unknown; installed before payloads were verified");
            }
        }

        Console.WriteLine("  Provider packages");
        if (probe.ExecutionProviderPackages.Count == 0)
        {
            Console.WriteLine("    none delivered by Windows");
        }
        else
        {
            foreach (var package in probe.ExecutionProviderPackages)
            {
                Console.WriteLine($"    {package.Provider,-32} {package.Package} {package.PackageVersion}");
                if (package.Problem is not null)
                {
                    Console.WriteLine($"      not registered: {package.Problem}");
                }
            }
        }

        Console.WriteLine("  Execution providers");
        if (probe.Devices.Count == 0)
        {
            Console.WriteLine("    none enumerated");
        }
        else
        {
            foreach (var device in probe.Devices)
            {
                var kind = device.DeviceType.ToString().ToUpperInvariant();
                Console.WriteLine($"    {device.ExecutionProvider,-32} {kind,-4} {device.Description ?? device.DeviceVendor ?? "unnamed"}");
            }
        }

        var selection = EpSelector.Select(probe);
        Console.WriteLine("  Selection");
        Console.WriteLine($"    {selection.Outcome}");
        Console.WriteLine($"    {selection.Reason}");

        if (probe.Problems.Count > 0)
        {
            Console.WriteLine("  Problems");
            foreach (var problem in probe.Problems)
            {
                Console.WriteLine($"    {problem}");
            }
        }

        Console.WriteLine();
        Console.WriteLine(string.Format(
            CultureInfo.InvariantCulture,
            "Captured {0:yyyy-MM-dd HH:mm:ss}Z. Run with --json to capture this machine as a test fixture.",
            probe.CapturedAt.UtcDateTime));
    }
}
