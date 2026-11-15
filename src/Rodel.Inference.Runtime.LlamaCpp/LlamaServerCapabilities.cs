// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Text.Json;

namespace Rodel.Inference.Runtime.LlamaCpp;

/// <summary>Checks what the worker initialized, rather than assuming a successful launch enabled it.</summary>
internal static class LlamaServerCapabilities
{
    internal static async Task VerifySpeculationAsync(HttpClient http, CancellationToken cancellationToken)
    {
        using var response = await http.GetAsync(new Uri("slots", UriKind.Relative),
            HttpCompletionOption.ResponseHeadersRead, cancellationToken).ConfigureAwait(false);
        response.EnsureSuccessStatusCode();
        await response.Content.LoadIntoBufferAsync(1024 * 1024, cancellationToken).ConfigureAwait(false);
        using var document = JsonDocument.Parse(await response.Content.ReadAsStringAsync(cancellationToken).ConfigureAwait(false));
        if (!HasSpeculativeSlots(document.RootElement))
        {
            throw new InvalidOperationException(
                "The llama.cpp worker did not enable the requested speculative decoding. "
                + "GET /slots must report speculative=true for every slot; inspect the worker startup log for model/backend compatibility errors.");
        }
    }

    internal static bool HasSpeculativeSlots(JsonElement slots) =>
        slots.ValueKind == JsonValueKind.Array && slots.GetArrayLength() > 0
        && slots.EnumerateArray().All(slot => slot.ValueKind == JsonValueKind.Object
            && slot.TryGetProperty("speculative", out var enabled) && enabled.ValueKind == JsonValueKind.True);
}
