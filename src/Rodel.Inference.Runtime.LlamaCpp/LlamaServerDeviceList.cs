// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Globalization;
using System.Text.RegularExpressions;

namespace Rodel.Inference.Runtime.LlamaCpp;

/// <summary>
/// Reads the device list <c>llama-server --list-devices</c> prints.
/// </summary>
/// <remarks>
/// <para>
/// <b>Why parse a subprocess instead of calling NVML or DXGI.</b> These numbers come from
/// <c>ggml_backend_dev_memory</c>, which is the same call the loader itself will make. Any other
/// source can disagree with the allocator, and an estimate that disagrees with the allocator is
/// worse than no estimate. It also covers every backend at once — Vulkan, SYCL and HIP devices that
/// a vendor library cannot see — and keeps vendor native code out of the control-plane process,
/// which the architecture forbids for good reason.
/// </para>
/// <para>
/// The alternative was rejected on evidence as well: DXGI reports WDDM shared system memory as part
/// of a device's budget, which is the mechanism behind the integrated-GPU overcounting in ollama
/// <see href="https://github.com/ollama/ollama/issues/12342">#12342</see> and
/// <see href="https://github.com/ollama/ollama/issues/8181">#8181</see>. ollama reached the same
/// conclusion and made this its primary discovery path.
/// </para>
/// </remarks>
public static partial class LlamaServerDeviceList
{
    /// <summary>The arguments that make <c>llama-server</c> print its devices and exit.</summary>
    /// <remarks>
    /// <c>--offline</c> keeps a probe from touching the network, so device discovery on a machine
    /// behind a proxy fails as "no devices" rather than as a stalled start-up.
    /// </remarks>
    public static IReadOnlyList<string> ProbeArguments { get; } = ["--list-devices", "--offline"];

    /// <summary>
    /// Parses the printed device list.
    /// </summary>
    /// <param name="output">Everything the probe wrote to stdout and stderr.</param>
    /// <returns>The devices, in the order the backend reported them.</returns>
    /// <remarks>
    /// Backend banners and warnings share the stream with the list, so lines are matched on shape
    /// rather than on position.
    /// </remarks>
    public static IReadOnlyList<DeviceInfo> Parse(string output)
    {
        ArgumentNullException.ThrowIfNull(output);

        const ulong BytesPerMib = 1024UL * 1024UL;

        var devices = new List<DeviceInfo>();
        foreach (var line in output.Split('\n'))
        {
            var match = DeviceLine().Match(line);
            if (!match.Success)
            {
                continue;
            }

            if (!ulong.TryParse(match.Groups["total"].ValueSpan, NumberStyles.None, CultureInfo.InvariantCulture, out var total)
                || !ulong.TryParse(match.Groups["free"].ValueSpan, NumberStyles.None, CultureInfo.InvariantCulture, out var free)
                || total > ulong.MaxValue / BytesPerMib
                || free > ulong.MaxValue / BytesPerMib)
            {
                continue;
            }

            var id = match.Groups["id"].Value;
            var name = match.Groups["name"].Value.Trim();

            devices.Add(new DeviceInfo(
                id,
                name,
                BackendOf(id),
                total * BytesPerMib,
                free * BytesPerMib,
                IsIntegrated(name)));
        }

        return devices;
    }

    /// <summary>
    /// Names the backend that owns a device id.
    /// </summary>
    /// <param name="id">A device id such as <c>CUDA0</c>.</param>
    /// <returns>The lowercase backend name.</returns>
    private static string BackendOf(string id)
    {
        var end = 0;
        while (end < id.Length && !char.IsAsciiDigit(id[end]))
        {
            end++;
        }

        return id[..end].ToLowerInvariant();
    }

    /// <summary>
    /// Decides whether a device shares system memory with the CPU.
    /// </summary>
    /// <param name="description">The device description the backend printed.</param>
    /// <returns>True when the device is integrated.</returns>
    /// <remarks>
    /// The list output does not carry <c>GGML_BACKEND_DEVICE_TYPE_IGPU</c>, so the description is
    /// the only signal available. This is a reported fact, not a disqualification: on Apple Silicon
    /// and on an APU the shared memory is the fast path, and excluding those devices would make the
    /// machines behind ollama <see href="https://github.com/ollama/ollama/issues/5426">#5426</see>
    /// and <see href="https://github.com/ollama/ollama/issues/6282">#6282</see> look GPU-less.
    /// </remarks>
    public static bool IsIntegrated(string description)
    {
        ArgumentNullException.ThrowIfNull(description);

        return IntegratedMarker().IsMatch(description);
    }

    // "  CUDA0: NVIDIA GeForce RTX 4070 Laptop GPU (8188 MiB, 7213 MiB free)"
    // The format string is `  %s: %s (%zu MiB, %zu MiB free)` in llama.cpp/common/arg.cpp.
    [GeneratedRegex(
        @"^\s{2}(?<id>[A-Za-z][A-Za-z0-9_]*\d+):\s+(?<name>.+?)\s+\((?<total>\d+)\s+MiB,\s+(?<free>\d+)\s+MiB free\)\s*$",
        RegexOptions.ExplicitCapture)]
    private static partial Regex DeviceLine();

    [GeneratedRegex(
        @"\b(iGPU|integrated|Radeon(\(TM\))?\s+Graphics|Iris\s+Xe|UHD\s+Graphics|HD\s+Graphics|Adreno|Mali|Apple\s+M\d)",
        RegexOptions.IgnoreCase)]
    private static partial Regex IntegratedMarker();
}
