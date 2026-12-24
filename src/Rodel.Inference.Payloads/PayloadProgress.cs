// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference.Payloads;

/// <summary>
/// How far a payload transfer has got.
/// </summary>
/// <param name="Asset">The release asset being fetched.</param>
/// <param name="BytesCompleted">Bytes written so far.</param>
/// <param name="TotalBytes">The size the release API declared.</param>
/// <remarks>
/// <para>
/// The name and the total are carried because without them there is nothing to draw. This replaced
/// an <c>IProgress&lt;long&gt;</c> that reported a running byte count and nothing else — a value no
/// caller could turn into a progress bar, which is why every call site passed <c>null</c> and a
/// three-hundred-megabyte download reported nothing at all.
/// </para>
/// <para>
/// Declared here rather than reusing <c>Rodel.Inference.Core.DownloadProgress</c>: this is the
/// shared payload layer and it does not reference Core, deliberately, so that two backends can fetch
/// payloads without either of them depending on the model store.
/// </para>
/// </remarks>
public readonly record struct PayloadProgress(string Asset, long BytesCompleted, long TotalBytes)
{
    /// <summary>Completion fraction, when the total is known.</summary>
    public double? Fraction => TotalBytes > 0 ? (double)BytesCompleted / TotalBytes : null;
}
