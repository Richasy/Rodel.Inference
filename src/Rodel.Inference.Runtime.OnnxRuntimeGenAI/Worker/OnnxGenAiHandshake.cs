// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference.Runtime.Onnx;

/// <summary>
/// Completes a worker's startup handshake, transferring ownership of the process only on success.
/// </summary>
/// <remarks>
/// <para>
/// <b>Ownership transfers on a ready frame and on nothing else.</b> The failure this exists to
/// prevent is a leaked process and Job handle when the handshake does not complete — a caller
/// cancelling mid-handshake, a worker that dies, a malformed frame. On every one of those paths the
/// process tree must be killed and its handles disposed; on a ready frame the channel takes them and
/// nothing is discarded. Expressing that as one seam keeps the ownership rule in a single place and
/// lets it be asserted deterministically with fakes, without a real process.
/// </para>
/// <para>
/// The discard is run in a <c>finally</c>, so a cancellation or an exception from reading the first
/// frame cleans up before it propagates.
/// </para>
/// </remarks>
internal static class OnnxGenAiHandshake
{
    private static readonly IReadOnlyDictionary<string, ulong> EmptyMemory = new Dictionary<string, ulong>();

    /// <summary>
    /// Reads the first frame and either builds a ready handshake or a failure, discarding the worker
    /// unless it became ready.
    /// </summary>
    /// <param name="payloadId">The payload id, for the failure message.</param>
    /// <param name="readFirstFrame">Reads the worker's first frame; may throw on cancellation.</param>
    /// <param name="onReady">Builds the channel that takes ownership of the process on success.</param>
    /// <param name="snapshotError">Best-effort worker error text for a failure with no frame detail.</param>
    /// <param name="discard">Kills the process tree and disposes the process, job and stderr drain.</param>
    /// <param name="cancellationToken">The caller's cancellation token.</param>
    /// <returns>The handshake outcome.</returns>
    public static async ValueTask<OnnxGenAiWorkerHandshake> CompleteAsync(
        string payloadId,
        Func<CancellationToken, ValueTask<OnnxGenAiResponseFrame?>> readFirstFrame,
        Func<IOnnxGenAiWorkerChannel> onReady,
        Func<ValueTask<string?>> snapshotError,
        Func<ValueTask> discard,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(readFirstFrame);
        ArgumentNullException.ThrowIfNull(onReady);
        ArgumentNullException.ThrowIfNull(snapshotError);
        ArgumentNullException.ThrowIfNull(discard);

        var transferred = false;
        try
        {
            OnnxGenAiResponseFrame? frame;
            try
            {
                frame = await readFirstFrame(cancellationToken).ConfigureAwait(false);
            }
            catch (OnnxGenAiProtocolException failure)
            {
                return new OnnxGenAiWorkerHandshake(
                    null,
                    EmptyMemory,
                    false,
                    new InferenceError(
                        InferenceErrorKind.ModelLoadFailed,
                        $"The worker for the {payloadId} payload sent a malformed startup frame.",
                        failure.Message));
            }

            if (frame is { Type: OnnxGenAiFrames.Ready })
            {
                if (OnnxGenAiProtocol.DescribeProtocolMismatch(frame.ProtocolVersion) is { } mismatch)
                {
                    return new OnnxGenAiWorkerHandshake(
                        null,
                        EmptyMemory,
                        false,
                        new InferenceError(InferenceErrorKind.ModelLoadFailed, mismatch));
                }

                var channel = onReady();
                transferred = true;
                return new OnnxGenAiWorkerHandshake(
                    channel,
                    frame.DeviceMemory ?? EmptyMemory,
                    frame.DeviceMemoryKnown ?? false,
                    Failure: null);
            }

            var detail = frame?.Error?.Detail ?? await snapshotError().ConfigureAwait(false);
            return new OnnxGenAiWorkerHandshake(
                null,
                EmptyMemory,
                false,
                new InferenceError(
                    InferenceErrorKind.ModelLoadFailed,
                    frame?.Error?.Message ?? $"The worker for the {payloadId} payload did not become ready.",
                    detail));
        }
        finally
        {
            if (!transferred)
            {
                await discard().ConfigureAwait(false);
            }
        }
    }
}
