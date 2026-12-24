// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using Microsoft.Extensions.Logging;
using System.Globalization;
using System.Text;

namespace Rodel.Inference.Core;

/// <summary>
/// An <see cref="ILoggerProvider"/> that writes every category to one rolling file.
/// </summary>
/// <remarks>
/// <para>
/// Written here rather than taken as a dependency. <c>Microsoft.Extensions.Logging</c> has no file
/// provider of its own, and none of the third-party ones declares NativeAOT support for this target
/// framework — so a dependency would be a package to verify on every upgrade in exchange for about
/// two hundred lines.
/// </para>
/// <para>
/// Registering a provider rather than logging directly is what makes the framework's own messages
/// land in the file too. Kestrel's bind failures and unhandled request exceptions are the ones a
/// support ticket needs, and this daemon does not write those itself.
/// </para>
/// </remarks>
public sealed class FileLoggerProvider : ILoggerProvider
{
    private readonly FileLogWriter _writer;
    private readonly LogLevel _minimum;

    /// <summary>Creates the provider and opens the file.</summary>
    /// <param name="options">Where to write and how much to keep.</param>
    public FileLoggerProvider(FileLogOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);

        _writer = new FileLogWriter(options);
        _minimum = options.MinimumLevel;
    }

    /// <summary>The file being written.</summary>
    public string Path => _writer.Path;

    /// <summary>Why the log file could not be opened, or null when it was.</summary>
    public string? Failure => _writer.Failure;

    /// <inheritdoc />
    public ILogger CreateLogger(string categoryName) => new FileLogger(_writer, _minimum, categoryName);

    /// <inheritdoc />
    public void Dispose() => _writer.Dispose();

    private sealed class FileLogger(FileLogWriter writer, LogLevel minimum, string category) : ILogger
    {
        public IDisposable? BeginScope<TState>(TState state)
            where TState : notnull => null;

        public bool IsEnabled(LogLevel logLevel) => logLevel >= minimum && logLevel != LogLevel.None;

        public void Log<TState>(
            LogLevel logLevel,
            EventId eventId,
            TState state,
            Exception? exception,
            Func<TState, Exception?, string> formatter)
        {
            ArgumentNullException.ThrowIfNull(formatter);

            if (!IsEnabled(logLevel))
            {
                return;
            }

            var line = new StringBuilder(160);

            // UTC, and sortable. A daemon's log is read on a different machine from the one that
            // wrote it often enough that a local timestamp is a question rather than a fact.
            line.Append(DateTimeOffset.UtcNow.ToString("yyyy-MM-dd HH:mm:ss.fffZ", CultureInfo.InvariantCulture));
            line.Append("  ");
            line.Append(Level(logLevel));
            line.Append("  ");
            line.Append(category);

            if (eventId.Id != 0)
            {
                line.Append(string.Create(CultureInfo.InvariantCulture, $"[{eventId.Id}]"));
            }

            line.Append("  ");
            line.Append(formatter(state, exception));

            if (exception is not null)
            {
                line.Append(Environment.NewLine);
                line.Append(exception);
            }

            writer.Write(line.ToString());
        }

        private static string Level(LogLevel level) => level switch
        {
            LogLevel.Trace => "trce",
            LogLevel.Debug => "dbug",
            LogLevel.Information => "info",
            LogLevel.Warning => "warn",
            LogLevel.Error => "fail",
            _ => "crit",
        };
    }
}
