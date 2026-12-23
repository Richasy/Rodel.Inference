// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Reflection;
using System.Runtime.Versioning;

namespace Rodel.Inference.Tray;

/// <summary>
/// The three state icons, loaded once at the size the notification area asks for.
/// </summary>
/// <remarks>
/// The size is read from <c>SM_CXSMICON</c> rather than assumed to be 16. It is 16 at 100 %
/// scaling and 32 at 200 %, and handing the Shell a 16-pixel icon on a 200 % display is the blurry
/// tray icon everybody recognises — the complaint behind ollama
/// <a href="https://github.com/ollama/ollama/issues/16596">#16596</a>.
/// </remarks>
[SupportedOSPlatform("windows")]
internal sealed unsafe class IconSet : IDisposable
{
    private const uint LR_DEFAULTCOLOR = 0;
    private const uint IconResourceVersion = 0x00030000;

    private readonly Dictionary<TrayCondition, nint> _icons = [];
    private bool _disposed;

    private IconSet()
    {
    }

    /// <summary>Loads the icons from this assembly's resources.</summary>
    /// <returns>The loaded set.</returns>
    public static IconSet Load()
    {
        var size = Win32.GetSystemMetrics(Win32.SM_CXSMICON);
        if (size <= 0)
        {
            size = 16;
        }

        var set = new IconSet();
        set.Add(TrayCondition.Running, "running.ico", size);
        set.Add(TrayCondition.Stopped, "stopped.ico", size);
        set.Add(TrayCondition.AuthRequired, "foreign.ico", size);
        set.Add(TrayCondition.Foreign, "foreign.ico", size);
        return set;
    }

    /// <summary>The handle for one condition, or zero when it could not be loaded.</summary>
    /// <param name="condition">The condition.</param>
    /// <returns>An icon handle.</returns>
    public nint this[TrayCondition condition] =>
        _icons.TryGetValue(condition, out var icon) ? icon : 0;

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;

        foreach (var icon in _icons.Values)
        {
            if (icon != 0)
            {
                _ = Win32.DestroyIcon(icon);
            }
        }

        _icons.Clear();
    }

    private void Add(TrayCondition condition, string name, int size)
    {
        var bytes = Read(name);
        if (bytes.Length == 0 || !IconDirectory.TrySelect(bytes, size, out var offset, out var length))
        {
            return;
        }

        fixed (byte* image = &bytes[offset])
        {
            var icon = Win32.CreateIconFromResourceEx(
                image,
                (uint)length,
                isIcon: true,
                IconResourceVersion,
                size,
                size,
                LR_DEFAULTCOLOR);

            if (icon != 0)
            {
                _icons[condition] = icon;
            }
        }
    }

    private static byte[] Read(string name)
    {
        var assembly = typeof(IconSet).Assembly;

        // Located by suffix rather than by a composed resource name: the manifest name depends on
        // the root namespace and the folder, and a rename would otherwise fail silently at run time
        // with an icon-less tray rather than at build time.
        var resource = Array.Find(
            assembly.GetManifestResourceNames(),
            candidate => candidate.EndsWith(name, StringComparison.OrdinalIgnoreCase));

        if (resource is null)
        {
            return [];
        }

        using var stream = assembly.GetManifestResourceStream(resource);
        if (stream is null)
        {
            return [];
        }

        using var buffer = new MemoryStream();
        stream.CopyTo(buffer);
        return buffer.ToArray();
    }
}
