// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Text.Json;
using System.Text.Json.Nodes;

namespace Rodel.Inference;

/// <summary>
/// Unified validation for <see cref="InferenceRequest"/> across Client mode, Embedded mode, and
/// Microsoft.Extensions.AI translation so invalid requests fail identically before transport or
/// worker admission.
/// </summary>
internal static class InferenceRequestValidator
{
    public static void Validate(InferenceRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(request.Messages);

        ValidateSampling(request.Sampling);
        request.ToolChoice?.Validate(request.Tools);

        var hasTools = request.Tools is { Count: > 0 };
        if (hasTools)
        {
            var seenNames = new HashSet<string>(StringComparer.Ordinal);
            foreach (var tool in request.Tools!)
            {
                ArgumentNullException.ThrowIfNull(tool);
                if (string.IsNullOrWhiteSpace(tool.Name))
                {
                    throw new ArgumentException("Every tool definition must specify a non-empty name.", nameof(request));
                }

                if (!seenNames.Add(tool.Name))
                {
                    throw new ArgumentException($"Duplicate tool name '{tool.Name}' in Tools.", nameof(request));
                }

                ValidateJson(tool.ParametersSchema, $"Tools[{tool.Name}].ParametersSchema");
            }
        }

        if (request.Constraint is OutputConstraint.JsonSchema schema)
        {
            ValidateJson(schema.Schema, "OutputConstraint.JsonSchema");
        }
        else if (request.Constraint is OutputConstraint.Grammar { Gbnf.Length: > 0 }
            && request.ToolChoice is not ToolChoice.None
            && hasTools)
        {
            throw new ArgumentException(
                "'grammar' cannot be combined with 'tools': a grammar fixes the shape of the whole response.",
                nameof(request));
        }
    }

    public static void ValidateSampling(SamplingOptions? sampling)
    {
        if (sampling is null)
        {
            return;
        }

        if (sampling.ReasoningEffort is not null && string.IsNullOrWhiteSpace(sampling.ReasoningEffort))
        {
            throw new ArgumentException("'reasoning_effort' must not be empty or whitespace.", nameof(sampling));
        }

        if (sampling.ReasoningBudgetTokens is < -1)
        {
            throw new ArgumentOutOfRangeException(
                nameof(sampling),
                "'reasoning_budget_tokens' must be an integer of at least -1.");
        }
    }

    public static void ValidateJson(string? json, string parameterName)
    {
        if (string.IsNullOrWhiteSpace(json))
        {
            throw new ArgumentException($"Invalid JSON in {parameterName}: value must not be empty.", parameterName);
        }

        try
        {
            using var document = JsonDocument.Parse(json);
            if (document.RootElement.ValueKind == JsonValueKind.Null)
            {
                throw new ArgumentException($"Invalid JSON in {parameterName}: value must not be null.", parameterName);
            }
        }
        catch (JsonException failure)
        {
            throw new ArgumentException(
                $"Invalid JSON in {parameterName}: {failure.Message}",
                parameterName,
                failure);
        }
    }

    public static JsonNode ParseRequiredJson(string? json, string parameterName)
    {
        if (string.IsNullOrWhiteSpace(json))
        {
            throw new ArgumentException($"Invalid JSON in {parameterName}: value must not be empty.", parameterName);
        }

        try
        {
            return JsonNode.Parse(json)
                ?? throw new ArgumentException($"Invalid JSON in {parameterName}: value must not be null.", parameterName);
        }
        catch (JsonException failure)
        {
            throw new ArgumentException(
                $"Invalid JSON in {parameterName}: {failure.Message}",
                parameterName,
                failure);
        }
    }
}
