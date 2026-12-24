// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Text.Json;

namespace Rodel.Inference.Core;

internal sealed record AudioCppPackageMetadata(
    string Family,
    string Variant,
    string Precision,
    string ModelFile,
    string ModelSha256,
    long ModelSizeBytes,
    int MaxTokens,
    string ReadmeFile,
    ModelLicenseRequirement License,
    ModelConversionProvenance Conversion,
    IReadOnlyList<string> ThirdPartyFiles)
{
    public const string FileName = "rin-audio-model.json";
    private static readonly string[] RequiredThirdPartyFiles =
    [
        "THIRD_PARTY_NOTICES.md",
        "THIRD_PARTY_LICENSES/W2V-BERT-2.0-MIT.txt",
        "THIRD_PARTY_LICENSES/CAMPPlus-Apache-2.0.txt",
        "THIRD_PARTY_LICENSES/BigVGAN-MIT.txt",
        "THIRD_PARTY_LICENSES/Qwen3-Apache-2.0.txt",
        "THIRD_PARTY_LICENSES/Amphion-MIT.txt",
    ];

    public static AudioCppPackageMetadata Parse(string text)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(text);

        try
        {
            using var document = JsonDocument.Parse(text);
            var root = document.RootElement;
            if (RequiredInt(root, "schemaVersion") != 1)
            {
                throw new InvalidDataException("rin-audio-model.json has an unsupported schemaVersion.");
            }

            var family = RequiredString(root, "family");
            var variant = RequiredString(root, "variant");
            var precision = RequiredString(root, "precision");
            if (!string.Equals(family, "index_tts2", StringComparison.Ordinal)
                || !string.Equals(variant, "2.5", StringComparison.Ordinal))
            {
                throw new InvalidDataException(
                    "rin-audio-model.json must declare family 'index_tts2' and variant '2.5'.");
            }

            if (!string.Equals(precision, "orig", StringComparison.Ordinal))
            {
                throw new InvalidDataException(
                    "The first supported IndexTTS 2.5 package precision is 'orig'.");
            }

            var modelFile = RequiredPath(root, "modelFile");
            if (!modelFile.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase))
            {
                throw new InvalidDataException("rin-audio-model.json modelFile must name a GGUF file.");
            }

            var modelSha256 = RequiredString(root, "modelSha256").ToLowerInvariant();
            if (modelSha256.Length != 64 || !modelSha256.All(Uri.IsHexDigit))
            {
                throw new InvalidDataException(
                    "rin-audio-model.json modelSha256 must be 64 hexadecimal characters.");
            }

            var modelSize = RequiredLong(root, "modelSizeBytes");
            var maxTokens = RequiredInt(root, "maxTokens");
            if (modelSize <= 0 || maxTokens <= 0)
            {
                throw new InvalidDataException(
                    "rin-audio-model.json modelSizeBytes and maxTokens must be positive.");
            }

            if (!RequiredBoolean(root, "requiresVoiceReference")
                || RequiredBoolean(root, "supportsReferenceText"))
            {
                throw new InvalidDataException(
                    "IndexTTS 2.5 must require a voice reference and must not claim reference-text support.");
            }

            var expectedLanguages = new[] { "zh", "en", "ja", "es", "ar" };
            if (!RequiredStringArray(root, "supportedLanguages")
                .SequenceEqual(expectedLanguages, StringComparer.Ordinal))
            {
                throw new InvalidDataException(
                    "rin-audio-model.json supportedLanguages must be zh, en, ja, es, ar.");
            }

            if (!string.Equals(
                RequiredString(root, "instructionsOption"),
                "emotion_text",
                StringComparison.Ordinal))
            {
                throw new InvalidDataException(
                    "rin-audio-model.json instructionsOption must be 'emotion_text'.");
            }

            var source = root.GetProperty("source");
            var converter = root.GetProperty("converter");
            var conversion = new ModelConversionProvenance(
                RequiredString(source, "repository"),
                RequiredRevision(source, "revision"),
                RequiredString(converter, "repository"),
                RequiredRevision(converter, "revision"));
            if (conversion.SourceRepository is not "IndexTeam/IndexTTS-2.5"
                || conversion.ConverterRepository is not "0xShug0/audio.cpp")
            {
                throw new InvalidDataException(
                    "IndexTTS 2.5 conversion provenance names an unexpected source or converter.");
            }

            var license = root.GetProperty("license");
            var licenseId = RequiredString(license, "id");
            var terms = RequiredString(license, "terms");
            const string expectedTerms = "https://github.com/index-tts/index-tts/blob/"
                + "a371df7d0746a0ae7fdf075798b6b04e34a0132e/LICENSE_ZH.txt";
            if (!string.Equals(
                    licenseId,
                    "bilibili-model-license",
                    StringComparison.Ordinal)
                || !string.Equals(terms, expectedTerms, StringComparison.Ordinal))
            {
                throw new InvalidDataException(
                    "rin-audio-model.json must bind bilibili-model-license to the immutable "
                    + "official source revision.");
            }

            if (!RequiredBoolean(license, "acceptanceRequired"))
            {
                throw new InvalidDataException(
                    "rin-audio-model.json must require explicit license acceptance.");
            }

            var readmeFile = RequiredPath(root, "readmeFile");
            var licenseFile = RequiredPath(license, "file");
            var englishLicenseFile = RequiredPath(license, "englishFile");
            var noticeFile = RequiredPath(license, "notice");
            if (readmeFile is not "README.md"
                || licenseFile is not "LICENSE_ZH.txt"
                || englishLicenseFile is not "LICENSE"
                || noticeFile is not "NOTICE")
            {
                throw new InvalidDataException(
                    "The audio.cpp package must keep README.md, LICENSE_ZH.txt, LICENSE and NOTICE at its root.");
            }

            var thirdPartyFiles = RequiredStringArray(root, "thirdPartyFiles")
                .Select(path => ValidatePath(path, "thirdPartyFiles"))
                .ToList();
            if (!thirdPartyFiles.SequenceEqual(RequiredThirdPartyFiles, StringComparer.Ordinal))
            {
                throw new InvalidDataException(
                    "rin-audio-model.json does not declare the complete third-party license set.");
            }

            return new AudioCppPackageMetadata(
                family,
                variant,
                precision,
                modelFile,
                modelSha256,
                modelSize,
                maxTokens,
                readmeFile,
                new ModelLicenseRequirement(
                    licenseId,
                    terms,
                    licenseFile,
                    englishLicenseFile,
                    noticeFile),
                conversion,
                thirdPartyFiles);
        }
        catch (Exception failure) when (failure is
            JsonException or KeyNotFoundException or InvalidOperationException)
        {
            throw new InvalidDataException(
                $"Invalid rin-audio-model.json: {failure.Message}",
                failure);
        }
    }

    private static string RequiredPath(JsonElement element, string property)
    {
        return ValidatePath(RequiredString(element, property), property);
    }

    private static string ValidatePath(string value, string property)
    {
        var path = value.Replace('\\', '/');
        if (path.StartsWith('/')
            || path.Split('/').Any(segment =>
                segment.Length == 0
                || segment is "." or ".."
                || segment.Contains(':')))
        {
            throw new InvalidDataException(
                $"rin-audio-model.json {property} is not a safe relative path.");
        }

        return path;
    }

    private static string RequiredString(JsonElement element, string property)
    {
        var value = element.GetProperty(property).GetString();
        return string.IsNullOrWhiteSpace(value)
            ? throw new InvalidDataException(
                $"rin-audio-model.json {property} must not be empty.")
            : value;
    }

    private static int RequiredInt(JsonElement element, string property)
    {
        var value = element.GetProperty(property);
        return value.TryGetInt32(out var result)
            ? result
            : throw new InvalidDataException(
                $"rin-audio-model.json {property} must be an integer.");
    }

    private static long RequiredLong(JsonElement element, string property)
    {
        var value = element.GetProperty(property);
        return value.TryGetInt64(out var result)
            ? result
            : throw new InvalidDataException(
                $"rin-audio-model.json {property} must be an integer.");
    }

    private static bool RequiredBoolean(JsonElement element, string property)
    {
        var value = element.GetProperty(property);
        return value.ValueKind switch
        {
            JsonValueKind.True => true,
            JsonValueKind.False => false,
            _ => throw new InvalidDataException(
                $"rin-audio-model.json {property} must be a boolean."),
        };
    }

    private static string RequiredRevision(JsonElement element, string property)
    {
        var revision = RequiredString(element, property).ToLowerInvariant();
        if (revision.Length != 40 || !revision.All(Uri.IsHexDigit))
        {
            throw new InvalidDataException(
                $"rin-audio-model.json {property} must be a 40-character commit.");
        }

        return revision;
    }

    private static List<string> RequiredStringArray(
        JsonElement element,
        string property)
    {
        var value = element.GetProperty(property);
        if (value.ValueKind is not JsonValueKind.Array)
        {
            throw new InvalidDataException(
                $"rin-audio-model.json {property} must be an array.");
        }

        var items = new List<string>();
        foreach (var item in value.EnumerateArray())
        {
            if (item.ValueKind is not JsonValueKind.String
                || item.GetString() is not { Length: > 0 } text)
            {
                throw new InvalidDataException(
                    $"rin-audio-model.json {property} must contain non-empty strings.");
            }

            items.Add(text);
        }

        return items;
    }
}
