// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Diagnostics.CodeAnalysis;
using System.Globalization;

namespace Rodel.Inference.Core;

/// <summary>
/// Converts parsed front matter settings into validated <see cref="ModelLoadOptions"/> and
/// <see cref="SamplingOptions"/>.
/// </summary>
internal static class ProfileOptionsParser
{
    private static readonly string[] SpeculationKeys =
        ["speculationMaxTokens", "draftModel", "draftGpuLayers", "draftMinProbability"];

    private static readonly string[] MoeKeys = ["moeCpuLayers", "moeCpuShare"];

    // System.Threading.Timer rejects dueTime > uint.MaxValue - 1 ms (~49.71 days).
    internal static readonly TimeSpan MaxFiniteKeepAlive =
        TimeSpan.FromTicks((long)(uint.MaxValue - 1) * TimeSpan.TicksPerMillisecond);

    internal static bool TryBuildLoad(
        Dictionary<string, ProfileSetting> settings,
        out ModelLoadOptions load,
        [NotNullWhen(false)] out ProfileParseError? error)
    {
        load = new ModelLoadOptions();

        if (!TryInt(settings, "ctx", 1, out var context, out error)
            || !TryInt(settings, "gpuLayers", 0, out var gpuLayers, out error)
            || !TryInt(settings, "parallel", 1, out var parallel, out error))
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

        if (!TryBuildSpeculation(settings, out var speculation, out error)
            || !TryBuildMoe(settings, out var moe, out error))
        {
            return false;
        }

        var projector = ProjectorMode.Default;
        if (settings.TryGetValue("projector", out var projectorSetting)
            && !TryProjectorMode(projectorSetting.Value, out projector))
        {
            error = new ProfileParseError(
                projectorSetting.Line,
                $"'{projectorSetting.Value}' is not a projector mode. Use auto, cpu or off.");
            return false;
        }

        var keepAlive = new ModelLoadOptions().KeepAlive;
        if (settings.TryGetValue("keepAlive", out var alive)
            && !TryDuration(alive, ref keepAlive, out error))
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

    internal static bool TryBuildSampling(
        Dictionary<string, ProfileSetting> settings,
        out SamplingOptions? sampling,
        [NotNullWhen(false)] out ProfileParseError? error)
    {
        sampling = null;

        if (!TryFloat(settings, "temperature", out var temperature, out error)
            || !TryFloat(settings, "topP", out var topP, out error)
            || !TryFloat(settings, "repeatPenalty", out var repeatPenalty, out error)
            || !TryInt(settings, "topK", 1, out var topK, out error)
            || !TryInt(settings, "maxTokens", 1, out var maxTokens, out error)
            || !TryInt(settings, "reasoningBudget", -1, out var reasoningBudget, out error))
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
        if (settings.TryGetValue("stop", out var stopValue)
            && !ProfileFrontMatterParser.TryParseQuotedList(stopValue.Value, "stop", stopValue.Line, out stop, out error))
        {
            return false;
        }

        if (temperature is null && topP is null && topK is null && maxTokens is null
            && repeatPenalty is null && seed is null && stop.Count == 0
            && reasoningEffort is null && reasoningBudget is null)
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

    private static bool TryBuildSpeculation(
        Dictionary<string, ProfileSetting> settings,
        out SpeculationOptions? speculation,
        [NotNullWhen(false)] out ProfileParseError? error)
    {
        speculation = null;
        error = null;

        if (!settings.TryGetValue("speculation", out var spec))
        {
            if (SpeculationKeys.FirstOrDefault(settings.ContainsKey) is { } orphanKey)
            {
                error = new ProfileParseError(settings[orphanKey].Line, $"'{orphanKey}' requires 'speculation'.");
                return false;
            }

            return true;
        }

        var mode = Enum.GetValues<SpeculativeMode>().Cast<SpeculativeMode?>().FirstOrDefault(candidate =>
            string.Equals(new SpeculationOptions { Mode = candidate!.Value }.Algorithm, spec.Value, StringComparison.OrdinalIgnoreCase));
        if (mode is null)
        {
            error = new ProfileParseError(
                spec.Line,
                "Unknown speculative algorithm. Use ngram-simple, draft-simple, draft-eagle3, draft-dflash, draft-dflash2, draft-dspark, draft-lilicorr or draft-mtp.");
            return false;
        }

        if (!TryInt(settings, "speculationMaxTokens", 1, out var maximum, out error)
            || !TryInt(settings, "draftGpuLayers", 0, out var draftLayers, out error)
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

        try
        {
            speculation.Validate();
            return true;
        }
        catch (ArgumentException invalid)
        {
            error = new ProfileParseError(spec.Line, invalid.Message);
            return false;
        }
    }

    private static bool TryBuildMoe(
        Dictionary<string, ProfileSetting> settings,
        out MoeExpertCacheOptions? moe,
        [NotNullWhen(false)] out ProfileParseError? error)
    {
        moe = null;
        if (!TryFloat(settings, "moeCpuShare", out var cpuShare, out error))
        {
            return false;
        }

        if (!settings.TryGetValue("moeCacheMiB", out var cacheSetting))
        {
            if (MoeKeys.FirstOrDefault(settings.ContainsKey) is { } moeOrphan)
            {
                error = new ProfileParseError(settings[moeOrphan].Line, $"'{moeOrphan}' requires 'moeCacheMiB'.");
                return false;
            }

            return true;
        }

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

        try
        {
            moe.Validate();
            return true;
        }
        catch (ArgumentException invalid)
        {
            error = new ProfileParseError(cacheSetting.Line, invalid.Message);
            return false;
        }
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

    private static bool TryInt(
        Dictionary<string, ProfileSetting> settings,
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
        Dictionary<string, ProfileSetting> settings,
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

        if (!float.TryParse(raw.Value, CultureInfo.InvariantCulture, out var parsed)
            || !float.IsFinite(parsed)
            || parsed < 0)
        {
            error = new ProfileParseError(raw.Line, $"'{raw.Value}' is not a number for '{key}'.");
            return false;
        }

        value = parsed;
        return true;
    }

    private static bool TryDuration(
        ProfileSetting raw,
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
        var unitSeconds = unit switch
        {
            's' => 1.0,
            'm' => 60.0,
            'h' => 3600.0,
            _ => 0.0,
        };

        if (unitSeconds > 0)
        {
            text = text[..^1];
        }
        else
        {
            unitSeconds = 1.0;
        }

        if (!double.TryParse(text, CultureInfo.InvariantCulture, out var amount)
            || !double.IsFinite(amount)
            || amount < 0)
        {
            error = new ProfileParseError(
                raw.Line,
                $"'{raw.Value}' is not a duration. Write it as 30s, 30m, 2h, 0 to unload at once, "
                    + "or forever to hold until the memory is needed.");
            return false;
        }

        var totalSeconds = amount * unitSeconds;
        var totalTicks = totalSeconds * TimeSpan.TicksPerSecond;
        if (!double.IsFinite(totalTicks) || totalTicks > MaxFiniteKeepAlive.Ticks)
        {
            error = new ProfileParseError(
                raw.Line,
                $"'{raw.Value}' exceeds the maximum finite keepAlive duration (~49 days). "
                    + "Use 'forever' to hold until the memory is needed.");
            return false;
        }

        value = TimeSpan.FromTicks((long)Math.Round(totalTicks));
        return true;
    }
}
