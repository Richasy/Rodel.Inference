// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Reflection;
using System.Text.Json;

namespace Rodel.Inference.Core;

/// <summary>
/// The index snapshot compiled into this build.
/// </summary>
/// <remarks>
/// <para>
/// The last resort, so that a machine that has never reached the network still resolves the short
/// names that existed when it was built. It is always reported as a snapshot with its age, because
/// presenting a months-old crawl as current is the failure ADR 0002 D3 forbids.
/// </para>
/// <para>
/// This does not contradict "the binary holds algorithms, not facts". The facts here are a fallback
/// that announces itself as one, not the mechanism: the mechanism is the refresh, and a machine
/// with a network never reads this.
/// </para>
/// </remarks>
public static class EmbeddedModelIndex
{
    private const string ResourceName = "Rodel.Inference.Core.model-index.json";

    private static ModelIndex? _loaded;
    private static bool _attempted;

    /// <summary>
    /// Reads the built-in snapshot.
    /// </summary>
    /// <returns>The snapshot, or null when this build carries none.</returns>
    public static ModelIndex? Load()
    {
        if (_attempted)
        {
            return _loaded;
        }

        _attempted = true;

        using var stream = typeof(EmbeddedModelIndex).Assembly
            .GetManifestResourceStream(ResourceName);

        if (stream is null)
        {
            return null;
        }

        try
        {
            _loaded = JsonSerializer.Deserialize(stream, ModelIndexJsonContext.Default.ModelIndex);
        }
        catch (JsonException)
        {
            _loaded = null;
        }

        return _loaded;
    }
}
