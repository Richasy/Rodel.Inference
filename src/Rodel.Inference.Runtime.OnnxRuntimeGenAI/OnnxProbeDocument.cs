// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace Rodel.Inference.Runtime.Onnx;

[JsonSourceGenerationOptions(
    WriteIndented = true,
    UseStringEnumConverter = true,
    DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull)]
[JsonSerializable(typeof(OnnxProbe))]
internal sealed partial class ProbeJsonContext : JsonSerializerContext;

/// <summary>
/// Reads and writes a machine capture.
/// </summary>
/// <remarks>
/// The document is the deliverable of a visit to hardware the developer does not have, so it is
/// written for a person to read and paste: indented, with enum names rather than numbers, and with
/// non-ASCII left alone. The default encoder would escape a device description containing anything
/// outside ASCII into <c>\uXXXX</c>, which turns a capture nobody can eyeball into the one artifact
/// the whole approach depends on.
/// </remarks>
public static class OnnxProbeDocument
{
    /// <summary>The schema version this build writes and reads.</summary>
    public const int CurrentSchemaVersion = 1;

    private static readonly ProbeJsonContext Relaxed = new(new JsonSerializerOptions
    {
        WriteIndented = true,
        Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,

        // One spelling throughout. The document is meant to be read and pasted by a person, and a
        // capture whose top level is snake_case while its nested records are PascalCase reads as a
        // bug in the thing that produced it.
        PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower,

        // The generic converters, one per enum. The non-generic JsonStringEnumConverter cannot be
        // statically analysed and the AOT gate rejects it at the point it is introduced, which is
        // the whole reason that gate is on from the first commit.
        Converters =
        {
            new JsonStringEnumConverter<OnnxDeviceType>(),
            new JsonStringEnumConverter<NpuVendor>(),
            new JsonStringEnumConverter<OnnxRuntimeSource>(),
        },
    });

    /// <summary>
    /// Renders a capture as JSON.
    /// </summary>
    /// <param name="probe">The capture.</param>
    /// <returns>The document.</returns>
    public static string Write(OnnxProbe probe)
    {
        ArgumentNullException.ThrowIfNull(probe);
        return JsonSerializer.Serialize(probe, Relaxed.OnnxProbe);
    }

    /// <summary>
    /// Reads a capture back.
    /// </summary>
    /// <param name="json">The document.</param>
    /// <returns>The capture.</returns>
    /// <exception cref="JsonException">The document is not a capture this version understands.</exception>
    /// <remarks>
    /// The schema version is checked rather than carried. A field nobody validates is decoration,
    /// and the failure it would have prevented — an old capture silently read as a current one —
    /// is precisely the kind that produces a plausible answer from the wrong data.
    /// </remarks>
    public static OnnxProbe Read(string json)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(json);

        var probe = JsonSerializer.Deserialize(json, Relaxed.OnnxProbe)
            ?? throw new JsonException("The capture is empty.");

        return probe.SchemaVersion == CurrentSchemaVersion
            ? probe
            : throw new JsonException(
                $"This capture declares schema version {probe.SchemaVersion}; "
                + $"this build reads version {CurrentSchemaVersion}.");
    }
}
