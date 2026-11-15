// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference.Core;

/// <summary>
/// How long to refuse to restart a worker that keeps failing to start.
/// </summary>
/// <remarks>
/// <para>
/// A model that fails deterministically — a truncated file, a missing backend payload, weights no
/// configuration on this machine can hold — fails again on the next request, and on every request
/// after it. Without a delay each attempt costs a process launch and several seconds of a driver
/// initializing, so a client that retries turns one broken model into a permanent load on the
/// machine. ollama <see href="https://github.com/ollama/ollama/issues/2147">#2147</see> is that
/// failure with the count attached: a daemon that crash-looped 151 times.
/// </para>
/// <para>
/// Doubling from a second and stopping at half a minute. The cap matters more than the curve: a
/// ladder without one eventually refuses a model that has since been fixed, and the point is to
/// stop wasting the machine, not to give up.
/// </para>
/// </remarks>
public static class CrashBackoff
{
    /// <summary>The longest a failing model is held off, however many times it has failed.</summary>
    public static readonly TimeSpan Maximum = TimeSpan.FromSeconds(30);

    /// <summary>
    /// The delay after a given number of consecutive failed starts.
    /// </summary>
    /// <param name="consecutiveFailures">How many starts have failed in a row.</param>
    /// <returns>How long to wait before trying again.</returns>
    public static TimeSpan Delay(int consecutiveFailures)
    {
        if (consecutiveFailures <= 0)
        {
            return TimeSpan.Zero;
        }

        // Shifting past the cap's exponent would overflow long before it mattered, so the ladder is
        // clamped at the exponent rather than at the product.
        var steps = Math.Min(consecutiveFailures - 1, 6);
        var seconds = 1L << steps;
        var delay = TimeSpan.FromSeconds(seconds);
        return delay > Maximum ? Maximum : delay;
    }
}
