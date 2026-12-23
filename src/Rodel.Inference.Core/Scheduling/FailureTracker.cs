// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

namespace Rodel.Inference.Core;

/// <summary>
/// Tracks consecutive launch failures per normalized <see cref="WorkerKey"/> for crash backoff.
/// All operations require the caller to hold the scheduler's synchronization lock.
/// </summary>
internal sealed class FailureTracker
{
    private readonly Dictionary<WorkerKey, FailureRecord> _failures = [];

    public void ThrowIfBackingOff(WorkerKey key, ModelId model, DateTimeOffset now)
    {
        if (!_failures.TryGetValue(key, out var record))
        {
            return;
        }

        var remaining = record.RetryAfter - now;
        if (remaining <= TimeSpan.Zero)
        {
            return;
        }

        throw new ModelLoadException(new InferenceError(
            InferenceErrorKind.ModelLoadFailed,
            $"'{model.Name}' failed to start {record.Failures} time(s) in a row; "
                + $"not retrying for another {remaining.TotalSeconds:F0}s.",
            record.Detail));
    }

    public ModelLoadException RecordFailure(
        WorkerKey key,
        ModelId model,
        Exception failure,
        FitRemedy? remedy,
        DateTimeOffset now)
    {
        var failures = _failures.TryGetValue(key, out var previous) ? previous.Failures + 1 : 1;
        _failures[key] = new FailureRecord(
            failures,
            now + CrashBackoff.Delay(failures),
            failure.Message);

        var message = remedy is null
            ? $"'{model.Name}' failed to start."
            : $"'{model.Name}' failed to start, and failed again with {remedy.Summary}.";

        return new ModelLoadException(
            new InferenceError(InferenceErrorKind.ModelLoadFailed, message, failure.Message),
            failure);
    }

    public void Clear(WorkerKey key) => _failures.Remove(key);

    private sealed record FailureRecord(int Failures, DateTimeOffset RetryAfter, string Detail);
}
