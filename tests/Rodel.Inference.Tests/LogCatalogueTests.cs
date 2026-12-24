// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Microsoft.Extensions.Logging;
using Rodel.Inference.Runtime.LlamaCpp;
using Rodel.Inference.Server;
using System.Globalization;
using System.Reflection;

namespace Rodel.Inference.Tests;

/// <summary>
/// Pins every log event's number, level and structured field names.
/// </summary>
/// <remarks>
/// <para>
/// An event id is an operational contract: it is what a support runbook, an ETW query or a Windows
/// Event Log filter selects on, and renumbering one silently breaks every consumer while the daemon
/// keeps running perfectly. The field names are the same kind of contract for structured logging.
/// The prose is deliberately not pinned — rewording a message helps a reader and breaks nobody.
/// </para>
/// <para>
/// The events are invoked rather than read from their attributes, so what is asserted is what the
/// generator actually emitted. The catalogue is closed: an event added, removed or renamed fails
/// here until it is recorded, which is how a declared-but-never-called event becomes visible.
/// </para>
/// </remarks>
[TestClass]
public sealed class LogCatalogueTests
{
    private static readonly Dictionary<string, (int Id, LogLevel Level, string[] Fields)> ServerEvents =
        new(StringComparer.Ordinal)
        {
            ["Starting"] = (1000, LogLevel.Information, ["Version", "Host", "Endpoint"]),
            ["Paths"] = (1001, LogLevel.Information, ["Models", "Runtimes", "LogFile"]),
            ["Accelerators"] = (1002, LogLevel.Information, ["Accelerators"]),
            ["AcceleratorProbeFailed"] = (1003, LogLevel.Warning, []),
            ["Stopping"] = (1004, LogLevel.Information, []),
            ["LogFileUnavailable"] = (1005, LogLevel.Warning, ["Path", "Reason"]),
            ["DiscoveryNoteUnavailable"] = (1006, LogLevel.Warning, ["Path"]),
            ["RequestFailed"] = (1010, LogLevel.Warning, ["Route", "Model", "Kind", "Reason"]),
            ["ProfileUnreadable"] = (1011, LogLevel.Warning, ["Name", "Reason"]),
        };

    private static readonly Dictionary<string, (int Id, LogLevel Level, string[] Fields)> RuntimeEvents =
        new(StringComparer.Ordinal)
        {
            ["WorkerLaunching"] = (1100, LogLevel.Information, ["Model", "Payload", "Port"]),
            ["WorkerReady"] = (1101, LogLevel.Information, ["ProcessId", "Model", "ElapsedMs"]),
            ["WorkerLaunchFailed"] = (1102, LogLevel.Error, ["Model"]),
            ["WorkerNotSupervised"] = (1104, LogLevel.Warning, ["ProcessId", "Reason"]),
            ["PayloadSawNoDevices"] = (1106, LogLevel.Warning, ["Payload", "Accelerator"]),
            ["PayloadFallback"] = (1107, LogLevel.Warning, ["Installed", "Requested", "Reason"]),
            ["BackendNotAccelerated"] = (1108, LogLevel.Warning, ["Build", "Payload", "Accelerator"]),
        };

    [TestMethod]
    public void ServerLog_MatchesTheRecordedCatalogue() => AssertCatalogue(typeof(ServerLog), ServerEvents);

    [TestMethod]
    public void RuntimeLog_MatchesTheRecordedCatalogue() => AssertCatalogue(typeof(RuntimeLog), RuntimeEvents);

    [TestMethod]
    public void EventNumbersAreUniqueAcrossTheWholeProduct()
    {
        var all = ServerEvents.Values.Select(e => e.Id).Concat(RuntimeEvents.Values.Select(e => e.Id)).ToList();

        CollectionAssert.AllItemsAreUnique(
            all,
            "Two events sharing a number make a log filter select both, which is worse than "
            + "selecting neither because it looks like it worked.");
    }

    private static void AssertCatalogue(
        Type declaring,
        Dictionary<string, (int Id, LogLevel Level, string[] Fields)> expected)
    {
        var methods = declaring
            .GetMethods(BindingFlags.Public | BindingFlags.Static)
            .Where(m => m.GetParameters() is [{ ParameterType.Name: nameof(ILogger) }, ..])
            .ToList();

        CollectionAssert.AreEquivalent(
            expected.Keys.ToList(),
            methods.Select(m => m.Name).ToList(),
            $"The set of events on {declaring.Name} changed.");

        foreach (var method in methods)
        {
            var (id, level, fields) = expected[method.Name];
            var recorder = new RecordingLogger();

            method.Invoke(null, [recorder, .. method.GetParameters().Skip(1).Select(Default)]);

            Assert.AreEqual(1, recorder.Entries.Count, method.Name);
            var entry = recorder.Entries[0];

            Assert.AreEqual(id, entry.EventId.Id, $"{method.Name} event number");
            Assert.AreEqual(level, entry.Level, $"{method.Name} level");
            CollectionAssert.AreEqual(fields, entry.Fields, $"{method.Name} structured fields");
        }
    }

    private static object? Default(ParameterInfo parameter)
    {
        var type = parameter.ParameterType;

        if (type == typeof(string))
        {
            return "x";
        }

        if (type == typeof(Exception))
        {
            return new InvalidOperationException("x");
        }

        return type.IsValueType ? Activator.CreateInstance(type) : null;
    }

    private sealed class RecordingLogger : ILogger
    {
        public List<(EventId EventId, LogLevel Level, string[] Fields)> Entries { get; } = [];

        public IDisposable? BeginScope<TState>(TState state)
            where TState : notnull => null;

        public bool IsEnabled(LogLevel logLevel) => true;

        public void Log<TState>(
            LogLevel logLevel,
            EventId eventId,
            TState state,
            Exception? exception,
            Func<TState, Exception?, string> formatter)
        {
            // The generated state is a read-only list of the named values plus {OriginalFormat};
            // the names are the structured contract a query selects on.
            var fields = state is IReadOnlyList<KeyValuePair<string, object?>> values
                ? values
                    .Select(pair => pair.Key)
                    .Where(key => !string.Equals(key, "{OriginalFormat}", StringComparison.Ordinal))
                    .ToArray()
                : [];

            Entries.Add((eventId, logLevel, fields));
            _ = formatter(state, exception).ToString(CultureInfo.InvariantCulture);
        }
    }
}
