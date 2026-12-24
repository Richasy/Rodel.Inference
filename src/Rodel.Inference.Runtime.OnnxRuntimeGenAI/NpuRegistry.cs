// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Microsoft.Win32;

namespace Rodel.Inference.Runtime.Onnx;

/// <summary>
/// Reads the compute-accelerator device registrations Windows keeps in the registry.
/// </summary>
/// <remarks>
/// <para>
/// Split from <see cref="NpuDetection"/> so that everything worth getting wrong is a pure function
/// of data a machine reported, and this half — which cannot be exercised without the hardware — has
/// no decisions in it at all. It reads keys and hands back what it found.
/// </para>
/// <para>
/// Reading only, and only under <c>HKEY_LOCAL_MACHINE</c>. A failure to read is reported as "no
/// registrations", which is the same answer a machine with no NPU gives: the caller distinguishes
/// "nothing present" from "present but unusable" using what the execution providers report, not
/// using whether a registry key could be opened.
/// </para>
/// </remarks>
public static class NpuRegistry
{
    private const string ClassKeyPath =
        @"SYSTEM\CurrentControlSet\Control\Class\" + NpuDetection.ComputeAcceleratorClassGuid;

    /// <summary>
    /// Reads every device registration under the compute-accelerator class.
    /// </summary>
    /// <returns>
    /// One dictionary per numbered subkey, holding that key's string values. Empty on a machine
    /// with no neural processor, and on any platform other than Windows.
    /// </returns>
    public static IReadOnlyList<IReadOnlyDictionary<string, string>> ReadRegistrations()
    {
        if (!OperatingSystem.IsWindows())
        {
            return [];
        }

        try
        {
            using var classKey = Registry.LocalMachine.OpenSubKey(ClassKeyPath);
            if (classKey is null)
            {
                return [];
            }

            var registrations = new List<IReadOnlyDictionary<string, string>>();

            foreach (var name in classKey.GetSubKeyNames())
            {
                // Device instances are numbered; the class also holds named subkeys such as
                // Configuration, which describe the class rather than any device.
                if (!IsInstanceKey(name))
                {
                    continue;
                }

                using var deviceKey = classKey.OpenSubKey(name);
                if (deviceKey is null)
                {
                    continue;
                }

                var values = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
                foreach (var value in deviceKey.GetValueNames())
                {
                    if (deviceKey.GetValue(value) is string text)
                    {
                        values[value] = text;
                    }
                }

                registrations.Add(values);
            }

            return registrations;
        }
        catch (Exception failure) when (failure is System.Security.SecurityException
            or UnauthorizedAccessException
            or IOException)
        {
            return [];
        }
    }

    private static bool IsInstanceKey(string name)
    {
        if (name.Length == 0)
        {
            return false;
        }

        foreach (var c in name)
        {
            if (!char.IsAsciiDigit(c))
            {
                return false;
            }
        }

        return true;
    }
}
