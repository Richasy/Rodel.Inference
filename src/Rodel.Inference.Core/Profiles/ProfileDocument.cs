// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Diagnostics.CodeAnalysis;
using System.Globalization;
using System.Text;

namespace Rodel.Inference.Core;

/// <summary>
/// Reads a profile document: front matter for the settings, the body for the prose.
/// </summary>
/// <remarks>
/// <para>
/// The format is Markdown with front matter because the document is overwhelmingly prose — a
/// system prompt and a few example exchanges — and every alternative makes prose the awkward part.
/// JSON has no multi-line string, so a prompt becomes one escaped line that no diff can read. YAML
/// puts the prose under a key, so it must be indented, and pasting in text that carries its own
/// indentation is a hazard. TOML quotes each block. Here the prose sits at column zero, code
/// samples are ordinary fenced blocks, and any editor already renders it.
/// </para>
/// <para>
/// This is a line scanner, not a Markdown parser, and deliberately so: <c>Rodel.Inference.Markdown</c>
/// is not packable and this assembly is, so referencing it would ship a package missing an
/// assembly. What matters is preserved — fenced content is opaque, so the realistic way somebody
/// writes <c>## user</c> into a prompt, which is showing what the format looks like, cannot be
/// mistaken for a separator.
/// </para>
/// </remarks>
public static class ProfileDocument
{
    /// <summary>The suffix identifying a profile document.</summary>
    public const string FileSuffix = ".profile.md";

    private const string FrontMatterFence = "---";
    private static readonly string[] SpeculationKeys = ["speculationMaxTokens", "draftModel", "draftGpuLayers", "draftMinProbability"];
    private static readonly string[] MoeKeys = ["moeCpuLayers", "moeCpuShare"];

    private static readonly string[] KnownKeys =
    [
        "model", "description", "ctx", "gpuLayers", "kvCache", "parallel", "keepAlive", "projector",
        "temperature", "topP", "topK", "maxTokens", "repeatPenalty", "seed", "stop",
        "reasoningEffort", "reasoningBudget",
        "speculation", "speculationMaxTokens",
        "draftModel", "draftGpuLayers", "draftMinProbability", "moeCacheMiB", "moeCpuLayers", "moeCpuShare",
    ];

    /// <summary>
    /// Parses a profile document.
    /// </summary>
    /// <param name="name">The profile's name, which comes from the file rather than the text.</param>
    /// <param name="text">The document.</param>
    /// <param name="profile">The parsed profile, when this returns true.</param>
    /// <param name="error">What is wrong and where, when this returns false.</param>
    /// <returns>Whether the document could be read.</returns>
    public static bool TryParse(
        string name,
        string text,
        [NotNullWhen(true)] out InferenceProfile? profile,
        [NotNullWhen(false)] out ProfileParseError? error)
    {
        ArgumentException.ThrowIfNullOrEmpty(name);
        ArgumentNullException.ThrowIfNull(text);

        profile = null;
        var lines = SplitLines(text.TrimStart('\uFEFF'));

        var start = 0;
        while (start < lines.Count && lines[start].Length == 0)
        {
            start++;
        }

        if (start >= lines.Count || lines[start].Trim() != FrontMatterFence)
        {
            error = new ProfileParseError(
                start + 1,
                "A profile starts with a front matter block delimited by '---', and its first key "
                    + "must be 'model'.");
            return false;
        }

        var settings = new Dictionary<string, (string Value, int Line)>(StringComparer.Ordinal);
        var index = start + 1;
        var closed = false;
        for (; index < lines.Count; index++)
        {
            var line = lines[index];
            if (line.Trim() == FrontMatterFence)
            {
                closed = true;
                index++;
                break;
            }

            var trimmed = line.Trim();
            if (trimmed.Length == 0 || trimmed[0] == '#')
            {
                continue;
            }

            var separator = trimmed.IndexOf(':', StringComparison.Ordinal);
            if (separator <= 0)
            {
                // A line with no colon at all inside front matter is almost never a mistyped
                // setting — a typo still carries its colon. It is the body, which means the '---'
                // that ends the block is missing. Naming the setting syntax here would point at
                // the prose and complain about the wrong thing.
                error = new ProfileParseError(
                    index + 1,
                    $"The front matter block is not closed by a '---' line, so '{trimmed}' was "
                        + "read as a setting.");
                return false;
            }

            var key = trimmed[..separator].Trim();
            var value = Unquote(trimmed[(separator + 1)..].Trim());

            var known = Array.Find(KnownKeys, candidate =>
                string.Equals(candidate, key, StringComparison.OrdinalIgnoreCase));
            if (known is null)
            {
                error = new ProfileParseError(
                    index + 1,
                    $"'{key}' is not a profile setting. Valid settings are: {string.Join(", ", KnownKeys)}.");
                return false;
            }

            if (!settings.TryAdd(known, (value, index + 1)))
            {
                error = new ProfileParseError(index + 1, $"'{known}' is set more than once.");
                return false;
            }
        }

        if (!closed)
        {
            error = new ProfileParseError(0, "The front matter block is not closed by a '---' line.");
            return false;
        }

        if (!settings.TryGetValue("model", out var model) || model.Value.Length == 0)
        {
            error = new ProfileParseError(0, "A profile must name a model with 'model:'.");
            return false;
        }

        if (!TryReadBody(lines, index, out var system, out var messages, out error))
        {
            return false;
        }

        if (!TryBuildLoad(settings, out var load, out error) ||
            !TryBuildSampling(settings, out var sampling, out error))
        {
            return false;
        }

        settings.TryGetValue("description", out var description);

        profile = new InferenceProfile
        {
            Name = name,
            Model = model.Value,
            Description = description.Value is { Length: > 0 } note ? note : null,
            System = system,
            Messages = messages,
            Load = load,
            Sampling = sampling,
        };

        error = null;
        return true;
    }

    /// <summary>
    /// Splits the body into the system prompt and the message prefix.
    /// </summary>
    /// <remarks>
    /// Fenced code is opaque, so a heading inside a fence is content. An indented heading is
    /// content too, because an ATX heading admits at most three spaces — which means a four-space
    /// indented code block is already handled without a rule of its own.
    /// </remarks>
    private static bool TryReadBody(
        List<string> lines,
        int start,
        out string? system,
        out IReadOnlyList<ChatMessage> messages,
        [NotNullWhen(false)] out ProfileParseError? error)
    {
        system = null;
        messages = [];
        error = null;

        var collected = new List<ChatMessage>();
        var segment = new List<string>();
        ChatRole? role = null;

        var fence = '\0';
        var fenceLength = 0;

        for (var index = start; index < lines.Count; index++)
        {
            var line = lines[index];

            if (fenceLength > 0)
            {
                if (IsClosingFence(line, fence, fenceLength))
                {
                    fenceLength = 0;
                }

                segment.Add(line);
                continue;
            }

            if (IsOpeningFence(line, out fence, out var opened))
            {
                fenceLength = opened;
                segment.Add(line);
                continue;
            }

            if (!TryReadHeading(line, out var level, out var heading))
            {
                segment.Add(Unescape(line));
                continue;
            }

            string? refusal = null;
            if (level != 2 || !TryReadRole(heading, out var next, out refusal))
            {
                if (refusal is not null)
                {
                    error = new ProfileParseError(index + 1, refusal);
                    return false;
                }

                segment.Add(Unescape(line));
                continue;
            }

            if (role is { } current)
            {
                collected.Add(ChatMessage.FromText(current, Join(segment)));
            }
            else
            {
                system = Join(segment) is { Length: > 0 } prompt ? prompt : null;
            }

            if (role == next)
            {
                error = new ProfileParseError(
                    index + 1,
                    $"Two '{heading}' messages in a row. A prefix alternates between them, so one "
                        + "of the pair is missing.");
                return false;
            }

            role = next;
            segment.Clear();
        }

        if (fenceLength > 0)
        {
            error = new ProfileParseError(0, "A fenced code block is not closed.");
            return false;
        }

        if (role is { } last)
        {
            collected.Add(ChatMessage.FromText(last, Join(segment)));
        }
        else
        {
            system = Join(segment) is { Length: > 0 } only ? only : null;
        }

        if (collected.Exists(message => message.Content is [ContentPart.Text { Value.Length: 0 }]))
        {
            error = new ProfileParseError(0, "A message in the prefix is empty.");
            return false;
        }

        messages = collected;
        return true;
    }

    /// <summary>Recognises the two role headings, and refuses the two that look like roles and are not.</summary>
    private static bool TryReadRole(string heading, out ChatRole role, out string? refusal)
    {
        refusal = null;

        if (string.Equals(heading, "user", StringComparison.OrdinalIgnoreCase))
        {
            role = ChatRole.User;
            return true;
        }

        if (string.Equals(heading, "assistant", StringComparison.OrdinalIgnoreCase))
        {
            role = ChatRole.Assistant;
            return true;
        }

        role = default;

        // Refused rather than treated as prose, because somebody who knows the three roles will
        // write these and would otherwise get a silently different document: the text would land
        // in whichever message it happened to follow.
        if (string.Equals(heading, "system", StringComparison.OrdinalIgnoreCase))
        {
            refusal = "The system prompt is the body above the first message, so there is no "
                + "'## system' heading. Change the level or the wording if this is prose.";
        }
        else if (string.Equals(heading, "tool", StringComparison.OrdinalIgnoreCase))
        {
            refusal = "A message prefix cannot carry a tool result, because nothing in it "
                + "requested one. Change the level or the wording if this is prose.";
        }

        return false;
    }

    /// <summary>Matches an ATX heading, which admits at most three spaces of indent.</summary>
    private static bool TryReadHeading(string line, out int level, out string text)
    {
        level = 0;
        text = string.Empty;

        var index = 0;
        while (index < line.Length && index < 3 && line[index] == ' ')
        {
            index++;
        }

        var hashes = 0;
        while (index < line.Length && line[index] == '#')
        {
            hashes++;
            index++;
        }

        if (hashes is 0 or > 6)
        {
            return false;
        }

        if (index < line.Length && line[index] is not (' ' or '\t'))
        {
            return false;
        }

        level = hashes;
        text = line[index..].Trim().TrimEnd('#').Trim();
        return true;
    }

    private static bool IsOpeningFence(string line, out char fence, out int length)
    {
        fence = '\0';
        length = 0;

        var index = 0;
        while (index < line.Length && index < 3 && line[index] == ' ')
        {
            index++;
        }

        if (index >= line.Length || line[index] is not ('`' or '~'))
        {
            return false;
        }

        fence = line[index];
        while (index < line.Length && line[index] == fence)
        {
            length++;
            index++;
        }

        if (length < 3)
        {
            length = 0;
            return false;
        }

        // A backtick fence's info string may not contain a backtick (CommonMark 4.5), which is
        // what keeps an inline code span from opening a block.
        return fence != '`' || !line[index..].Contains('`', StringComparison.Ordinal);
    }

    /// <summary>
    /// A closing fence uses the same character, is at least as long, and carries no info string.
    /// </summary>
    /// <remarks>
    /// The length rule is what lets a document quote a fence: a four-backtick block holds a
    /// three-backtick one. Without it, showing what this very format looks like would truncate
    /// the surrounding block.
    /// </remarks>
    private static bool IsClosingFence(string line, char fence, int opened)
    {
        var index = 0;
        while (index < line.Length && index < 3 && line[index] == ' ')
        {
            index++;
        }

        var length = 0;
        while (index < line.Length && line[index] == fence)
        {
            length++;
            index++;
        }

        return length >= opened && line[index..].Trim().Length == 0;
    }

    /// <summary>
    /// Removes the one backslash that stops a line being read as a heading.
    /// </summary>
    /// <remarks>
    /// The escape is CommonMark's own, and without unescaping it the backslash would survive into
    /// the prompt the model is sent — an escape that works and leaves a mark is half an escape.
    /// </remarks>
    private static string Unescape(string line)
    {
        var index = 0;
        while (index < line.Length && index < 3 && line[index] == ' ')
        {
            index++;
        }

        return index + 1 < line.Length && line[index] == '\\' && line[index + 1] == '#'
            ? string.Concat(line.AsSpan(0, index), line.AsSpan(index + 1))
            : line;
    }

    private static bool TryBuildLoad(
        Dictionary<string, (string Value, int Line)> settings,
        out ModelLoadOptions load,
        [NotNullWhen(false)] out ProfileParseError? error)
    {
        load = new ModelLoadOptions();

        if (!TryInt(settings, "ctx", 1, out var context, out error) ||
            !TryInt(settings, "gpuLayers", 0, out var gpuLayers, out error) ||
            !TryInt(settings, "parallel", 1, out var parallel, out error))
        {
            return false;
        }

        var cache = KvCacheType.F16;
        if (settings.TryGetValue("kvCache", out var kv))
        {
            if (!Enum.TryParse(kv.Value, ignoreCase: true, out cache) || !Enum.IsDefined(cache))
            {
                error = new ProfileParseError(
                    kv.Line,
                    $"'{kv.Value}' is not a cache width. Valid widths are: f16, q8_0, q4_0, f8_e4m3.");
                return false;
            }
        }

        SpeculationOptions? speculation = null;
        if (settings.TryGetValue("speculation", out var spec))
        {
            var mode = Enum.GetValues<SpeculativeMode>().Cast<SpeculativeMode?>().FirstOrDefault(candidate =>
                string.Equals(new SpeculationOptions { Mode = candidate!.Value }.Algorithm, spec.Value, StringComparison.OrdinalIgnoreCase));
            if (mode is null)
            {
                error = new ProfileParseError(spec.Line, "Unknown speculative algorithm. Use ngram-simple, draft-simple, draft-eagle3, draft-dflash, draft-dflash2, draft-dspark, draft-lilicorr or draft-mtp.");
                return false;
            }

            if (!TryInt(settings, "speculationMaxTokens", 1, out var maximum, out error))
            {
                return false;
            }

            if (!TryInt(settings, "draftGpuLayers", 0, out var draftLayers, out error)
                || !TryFloat(settings, "draftMinProbability", out var minimumProbability, out error))
            {
                return false;
            }

            ModelId? draft = null;
            if (settings.TryGetValue("draftModel", out var draftReference))
            {
                if (!ModelReference.TryParse(draftReference.Value, out var parsed) || !parsed.IsQualified)
                {
                    error = new ProfileParseError(draftReference.Line, "'draftModel' must be a qualified stored model reference.");
                    return false;
                }

                draft = new ModelId { Name = parsed.ToString() };
            }

            speculation = new SpeculationOptions
            {
                Mode = mode.Value,
                MaxDraftTokens = maximum ?? (mode == SpeculativeMode.NgramSimple ? 48 : 3),
                DraftModel = draft,
                DraftGpuLayers = draftLayers,
                DraftMinProbability = minimumProbability ?? 0,
            };
            try { speculation.Validate(); }
            catch (ArgumentException invalid)
            {
                error = new ProfileParseError(spec.Line, invalid.Message);
                return false;
            }
        }
        else if (SpeculationKeys.FirstOrDefault(settings.ContainsKey) is { } orphanKey)
        {
            error = new ProfileParseError(settings[orphanKey].Line, $"'{orphanKey}' requires 'speculation'.");
            return false;
        }

        MoeExpertCacheOptions? moe = null;
        if (!TryFloat(settings, "moeCpuShare", out var cpuShare, out error))
        {
            return false;
        }

        if (settings.TryGetValue("moeCacheMiB", out var cacheSetting))
        {
            var autoFit = string.Equals(cacheSetting.Value, "auto", StringComparison.OrdinalIgnoreCase);
            int? cacheBudget = null;
            if (!autoFit && !TryInt(settings, "moeCacheMiB", 1, out cacheBudget, out error))
            {
                return false;
            }

            int? cpuLayers = null;
            var allCpuLayers = false;
            if (settings.TryGetValue("moeCpuLayers", out var layers))
            {
                if (string.Equals(layers.Value, "all", StringComparison.OrdinalIgnoreCase))
                {
                    allCpuLayers = true;
                }
                else if (!TryInt(settings, "moeCpuLayers", 1, out cpuLayers, out error))
                {
                    return false;
                }
            }

            moe = new MoeExpertCacheOptions
            {
                CacheMiB = cacheBudget,
                AutoFit = autoFit,
                CpuExpertLayers = cpuLayers,
                AllCpuExpertLayers = allCpuLayers,
                CpuShare = autoFit ? cpuShare : cpuShare ?? 0,
            };
            try { moe.Validate(); }
            catch (ArgumentException invalid)
            {
                error = new ProfileParseError(cacheSetting.Line, invalid.Message);
                return false;
            }
        }
        else if (MoeKeys.FirstOrDefault(settings.ContainsKey) is { } moeOrphan)
        {
            error = new ProfileParseError(settings[moeOrphan].Line, $"'{moeOrphan}' requires 'moeCacheMiB'.");
            return false;
        }

        var projector = ProjectorMode.Default;
        if (settings.TryGetValue("projector", out var projectorSetting))
        {
            if (!TryProjectorMode(projectorSetting.Value, out projector))
            {
                error = new ProfileParseError(
                    projectorSetting.Line,
                    $"'{projectorSetting.Value}' is not a projector mode. Use auto, cpu or off.");
                return false;
            }
        }

        var keepAlive = new ModelLoadOptions().KeepAlive;
        if (settings.TryGetValue("keepAlive", out var alive) &&
            !TryDuration(alive, ref keepAlive, out error))
        {
            return false;
        }

        load = new ModelLoadOptions
        {
            ContextLength = context,
            GpuLayers = gpuLayers,
            ParallelSequences = parallel ?? 1,
            KvCacheType = cache,
            Speculation = speculation,
            MoeExpertCache = moe,
            ProjectorMode = projector,
            KeepAlive = keepAlive,
        };

        error = null;
        return true;
    }

    private static bool TryProjectorMode(string value, out ProjectorMode mode)
    {
        if (string.Equals(value, "auto", StringComparison.OrdinalIgnoreCase)
            || string.Equals(value, "default", StringComparison.OrdinalIgnoreCase))
        {
            mode = ProjectorMode.Default;
            return true;
        }

        if (string.Equals(value, "cpu", StringComparison.OrdinalIgnoreCase)
            || string.Equals(value, "host", StringComparison.OrdinalIgnoreCase))
        {
            mode = ProjectorMode.Host;
            return true;
        }

        if (string.Equals(value, "off", StringComparison.OrdinalIgnoreCase)
            || string.Equals(value, "disabled", StringComparison.OrdinalIgnoreCase))
        {
            mode = ProjectorMode.Disabled;
            return true;
        }

        mode = ProjectorMode.Default;
        return false;
    }

    private static bool TryBuildSampling(
        Dictionary<string, (string Value, int Line)> settings,
        out SamplingOptions? sampling,
        [NotNullWhen(false)] out ProfileParseError? error)
    {
        sampling = null;

        if (!TryFloat(settings, "temperature", out var temperature, out error) ||
            !TryFloat(settings, "topP", out var topP, out error) ||
            !TryFloat(settings, "repeatPenalty", out var repeatPenalty, out error) ||
            !TryInt(settings, "topK", 1, out var topK, out error) ||
            !TryInt(settings, "maxTokens", 1, out var maxTokens, out error) ||
            !TryInt(settings, "reasoningBudget", -1, out var reasoningBudget, out error))
        {
            return false;
        }

        string? reasoningEffort = null;
        if (settings.TryGetValue("reasoningEffort", out var effortRaw))
        {
            if (string.IsNullOrWhiteSpace(effortRaw.Value))
            {
                error = new ProfileParseError(effortRaw.Line, "'reasoningEffort' must not be empty.");
                return false;
            }

            reasoningEffort = effortRaw.Value;
        }

        ulong? seed = null;
        if (settings.TryGetValue("seed", out var raw))
        {
            if (!ulong.TryParse(raw.Value, CultureInfo.InvariantCulture, out var parsed))
            {
                error = new ProfileParseError(raw.Line, $"'{raw.Value}' is not a seed.");
                return false;
            }

            seed = parsed;
        }

        List<string> stop = [];
        if (settings.TryGetValue("stop", out var stopValue))
        {
            stop = ReadList(stopValue.Value);
            if (stop.Count == 0)
            {
                error = new ProfileParseError(
                    stopValue.Line,
                    "'stop' is a list of sequences, as in: stop: [\"</review>\", \"END\"]");
                return false;
            }
        }

        if (temperature is null && topP is null && topK is null && maxTokens is null &&
            repeatPenalty is null && seed is null && stop.Count == 0 &&
            reasoningEffort is null && reasoningBudget is null)
        {
            error = null;
            return true;
        }

        sampling = new SamplingOptions
        {
            Temperature = temperature,
            TopP = topP,
            TopK = topK,
            MaxTokens = maxTokens,
            RepeatPenalty = repeatPenalty,
            Seed = seed,
            StopSequences = stop,
            ReasoningEffort = reasoningEffort,
            ReasoningBudgetTokens = reasoningBudget,
        };

        error = null;
        return true;
    }

    private static bool TryInt(
        Dictionary<string, (string Value, int Line)> settings,
        string key,
        int minimum,
        out int? value,
        [NotNullWhen(false)] out ProfileParseError? error)
    {
        value = null;
        error = null;

        if (!settings.TryGetValue(key, out var raw))
        {
            return true;
        }

        if (!int.TryParse(raw.Value, CultureInfo.InvariantCulture, out var parsed) || parsed < minimum)
        {
            error = new ProfileParseError(
                raw.Line,
                $"'{raw.Value}' is not a whole number of at least {minimum} for '{key}'.");
            return false;
        }

        value = parsed;
        return true;
    }

    private static bool TryFloat(
        Dictionary<string, (string Value, int Line)> settings,
        string key,
        out float? value,
        [NotNullWhen(false)] out ProfileParseError? error)
    {
        value = null;
        error = null;

        if (!settings.TryGetValue(key, out var raw))
        {
            return true;
        }

        if (!float.TryParse(raw.Value, CultureInfo.InvariantCulture, out var parsed) ||
            !float.IsFinite(parsed) || parsed < 0)
        {
            error = new ProfileParseError(raw.Line, $"'{raw.Value}' is not a number for '{key}'.");
            return false;
        }

        value = parsed;
        return true;
    }

    /// <summary>
    /// Reads a keep-alive, which is a duration, <c>0</c> to unload immediately, or
    /// <c>forever</c> to hold until something else needs the memory.
    /// </summary>
    private static bool TryDuration(
        (string Value, int Line) raw,
        ref TimeSpan value,
        [NotNullWhen(false)] out ProfileParseError? error)
    {
        error = null;

        if (string.Equals(raw.Value, "forever", StringComparison.OrdinalIgnoreCase))
        {
            value = Timeout.InfiniteTimeSpan;
            return true;
        }

        var text = raw.Value;
        var unit = text.Length > 0 ? char.ToLowerInvariant(text[^1]) : '\0';
        var scale = unit switch
        {
            's' => TimeSpan.FromSeconds(1),
            'm' => TimeSpan.FromMinutes(1),
            'h' => TimeSpan.FromHours(1),
            _ => TimeSpan.Zero,
        };

        if (scale != TimeSpan.Zero)
        {
            text = text[..^1];
        }

        if (!double.TryParse(text, CultureInfo.InvariantCulture, out var amount) ||
            !double.IsFinite(amount) || amount < 0)
        {
            error = new ProfileParseError(
                raw.Line,
                $"'{raw.Value}' is not a duration. Write it as 30s, 30m, 2h, 0 to unload at once, "
                    + "or forever to hold until the memory is needed.");
            return false;
        }

        value = scale == TimeSpan.Zero ? TimeSpan.FromSeconds(amount) : scale * amount;
        return true;
    }

    private static List<string> ReadList(string value)
    {
        if (value.Length < 2 || value[0] != '[' || value[^1] != ']')
        {
            return [];
        }

        var items = new List<string>();
        var current = new StringBuilder();
        var quote = '\0';

        foreach (var character in value[1..^1])
        {
            if (quote != '\0')
            {
                if (character == quote)
                {
                    quote = '\0';
                }
                else
                {
                    current.Append(character);
                }

                continue;
            }

            switch (character)
            {
                case '"' or '\'':
                    quote = character;
                    break;
                case ',':
                    items.Add(current.ToString().Trim());
                    current.Clear();
                    break;
                default:
                    current.Append(character);
                    break;
            }
        }

        items.Add(current.ToString().Trim());
        items.RemoveAll(string.IsNullOrEmpty);
        return items;
    }

    private static string Unquote(string value) =>
        value.Length >= 2 && value[0] == value[^1] && value[0] is '"' or '\''
            ? value[1..^1]
            : value;

    private static string Join(List<string> segment) =>
        string.Join('\n', segment).Trim();

    private static List<string> SplitLines(string text)
    {
        var lines = new List<string>();
        var start = 0;

        for (var index = 0; index < text.Length; index++)
        {
            if (text[index] is not ('\n' or '\r'))
            {
                continue;
            }

            lines.Add(text[start..index]);
            if (text[index] == '\r' && index + 1 < text.Length && text[index + 1] == '\n')
            {
                index++;
            }

            start = index + 1;
        }

        lines.Add(text[start..]);
        return lines;
    }
}
