// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Globalization;

namespace Rodel.Inference.Runtime.LlamaCpp;

/// <summary>
/// Builds the command line a <c>llama-server</c> worker is launched with.
/// </summary>
/// <remarks>
/// <para>
/// Kept a pure function so every flag combination is testable without launching anything, which
/// matters because a wrong flag surfaces as a worker that starts and then behaves subtly wrongly.
/// </para>
/// <para>
/// The set is deliberately minimal. <c>llama-server</c> auto-detects layer offload, thread count
/// and flash attention, and its detection is better informed than ours — it can see the model after
/// loading it. Flags are passed only where the caller asked for something specific, which is the
/// same division Ollama settled on.
/// </para>
/// </remarks>
public static class LlamaServerArguments
{
    /// <summary>
    /// Builds the argument list.
    /// </summary>
    /// <param name="modelPath">Path to the weights.</param>
    /// <param name="port">Loopback port to listen on.</param>
    /// <param name="apiKey">Per-launch bearer token the control plane will present.</param>
    /// <param name="options">Load options.</param>
    /// <param name="projectorPath">Path to a multimodal projector, when the model has one.</param>
    /// <returns>The arguments, excluding the executable itself.</returns>
    public static IReadOnlyList<string> Build(
        string modelPath,
        int port,
        string apiKey,
        ModelLoadOptions options,
        string? projectorPath = null)
        => BuildCore(modelPath, port, apiKey, options, projectorPath, null);

    internal static IReadOnlyList<string> BuildCore(
        string modelPath, int port, string apiKey, ModelLoadOptions options, string? projectorPath, string? draftPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelPath);
        ArgumentException.ThrowIfNullOrWhiteSpace(apiKey);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(port);
        ArgumentNullException.ThrowIfNull(options);
        ValidateOptions(options);
        if (options.Speculation?.DraftModel is not null && draftPath is null)
            throw new ArgumentException("Resolve the draft artifact path before constructing worker arguments.", nameof(draftPath));

        var arguments = new List<string>
        {
            "--model", modelPath,

            // Bound to loopback: a worker is an implementation detail of this host, never a service
            // on the network, and it holds no authentication of its own beyond the launch token.
            "--host", "127.0.0.1",
            "--port", port.ToString(CultureInfo.InvariantCulture),
            "--api-key", apiKey,

            // Without this the server would apply the GGUF chat template itself. The control plane
            // owns rendering so that one canonical request shape can serve every wire protocol.
            "--jinja",

            // The per-buffer allocation lines the supervisor reconciles its estimate against are
            // only emitted at this verbosity. Without it the worker loads silently and the estimate
            // is never checked against what was really allocated.
            "--log-verbosity", "4",
        };

        if (projectorPath is not null && options.ProjectorMode != ProjectorMode.Disabled)
        {
            arguments.Add("--mmproj");
            arguments.Add(projectorPath);
            if (options.ProjectorMode == ProjectorMode.Host)
            {
                arguments.Add("--no-mmproj-offload");
            }
        }

        if (options.ContextLength is { } context)
        {
            arguments.Add("--ctx-size");
            arguments.Add(context.ToString(CultureInfo.InvariantCulture));
        }

        // Rodel's default is one sequence. Recent llama-server releases default to automatic
        // parallelism, so omitting one would change context allocation and the scheduler's promise.
        arguments.Add("--parallel");
        arguments.Add(options.ParallelSequences.ToString(CultureInfo.InvariantCulture));

        // Restricts the process to the embedding endpoints, which is why a purpose is part of what
        // a worker is rather than a per-request choice. Without it `/v1/embeddings` answers 400
        // with "This server does not support embeddings".
        if (options.Purpose is WorkerPurpose.Embed)
        {
            arguments.Add("--embeddings");
        }

        // Not `--embeddings --pooling rank` spelled out: the shorthand sets both, and the rank
        // pooling it selects replaces the pooling an ordinary embedding model needs — which is what
        // makes reranking a third purpose rather than a mode of the second. Without it `/v1/rerank`
        // answers 501 with "This server does not support reranking".
        if (options.Purpose is WorkerPurpose.Rerank)
        {
            arguments.Add("--reranking");
        }

        // Only passed when the caller was explicit. Omitting it leaves the server on its own
        // detection, which sees the loaded model and the live device state.
        if (options.GpuLayers is { } layers)
        {
            arguments.Add("--n-gpu-layers");
            arguments.Add(layers.ToString(CultureInfo.InvariantCulture));
        }

        if (options.BatchSize is { } batch)
        {
            arguments.Add("--batch-size");
            arguments.Add(batch.ToString(CultureInfo.InvariantCulture));
        }

        // Only passed when it differs from the default, so a command line stays readable and a
        // worker started with default settings is not spuriously distinguishable from one that was
        // asked for them.
        if (options.KvCacheType is not KvCacheType.F16)
        {
            var type = options.KvCacheType switch
            {
                KvCacheType.Q8_0 => "q8_0",
                KvCacheType.Q4_0 => "q4_0",
                KvCacheType.F8_E4M3 => "f8_e4m3",
                _ => "f16",
            };

            arguments.Add("--cache-type-k");
            arguments.Add(type);
            arguments.Add("--cache-type-v");
            arguments.Add(type);

            // A quantized V cache requires flash attention; without this the worker starts and then
            // fails on the first token rather than at launch.
            arguments.Add("--flash-attn");
            arguments.Add("on");
        }

        if (options.Speculation is { } speculation)
        {
            arguments.AddRange(["--spec-type", speculation.Algorithm,
                speculation.Mode == SpeculativeMode.NgramSimple ? "--spec-ngram-simple-size-m" : "--spec-draft-n-max",
                speculation.MaxDraftTokens.ToString(CultureInfo.InvariantCulture), "--slots"]);
            if (draftPath is not null)
                arguments.AddRange(["--spec-draft-model", draftPath]);
            if (speculation.DraftGpuLayers is { } draftLayers)
                arguments.AddRange(["--spec-draft-ngl", draftLayers.ToString(CultureInfo.InvariantCulture)]);
            if (speculation.Mode != SpeculativeMode.NgramSimple)
                arguments.AddRange(["--spec-draft-p-min", speculation.DraftMinProbability.ToString(CultureInfo.InvariantCulture)]);
        }

        if (options.MoeExpertCache is { } cache)
        {
            if (cache.AutoFit)
            {
                arguments.Add("--moe-cache-fit");
                if (cache.AllCpuExpertLayers)
                {
                    arguments.Add("--cpu-moe");
                }
                else if (cache.CpuExpertLayers is { } fitLayers)
                {
                    arguments.AddRange(["--n-cpu-moe", fitLayers.ToString(CultureInfo.InvariantCulture)]);
                }

                if (cache.CacheMiB is { } fitMiB)
                {
                    arguments.AddRange(["--moe-cache-mib", fitMiB.ToString(CultureInfo.InvariantCulture)]);
                }

                if (cache.CpuShare is { } fitShare)
                {
                    arguments.AddRange(["--moe-cache-cpu-share", fitShare.ToString(CultureInfo.InvariantCulture)]);
                }
            }
            else
            {
                if (cache.CpuExpertLayers is { } expertLayers)
                    arguments.AddRange(["--n-cpu-moe", expertLayers.ToString(CultureInfo.InvariantCulture)]);
                else
                    arguments.Add("--cpu-moe");
                arguments.AddRange(["--moe-cache-mib", cache.CacheMiB!.Value.ToString(CultureInfo.InvariantCulture),
                    "--moe-cache-cpu-share", (cache.CpuShare ?? 0f).ToString(CultureInfo.InvariantCulture)]);
            }
        }

        return arguments;
    }

    internal static void ValidateOptions(ModelLoadOptions options)
    {
        if (!Enum.IsDefined(options.KvCacheType))
        {
            throw new ArgumentOutOfRangeException(nameof(options));
        }

        if (!Enum.IsDefined(options.ProjectorMode))
        {
            throw new ArgumentOutOfRangeException(nameof(options), "Unknown projector placement mode.");
        }

        if (options.Speculation is { } speculation)
        {
            speculation.Validate();
            if (options.Purpose != WorkerPurpose.Generate)
            {
                throw new ArgumentException("Speculative decoding requires a generation worker.", nameof(options));
            }
        }

        if (options.MoeExpertCache is { } cache)
        {
            cache.Validate();
            if (options.Purpose != WorkerPurpose.Generate || options.GpuLayers == 0)
                throw new ArgumentException("MoE expert caching requires a generation worker with GPU-owned layers.", nameof(options));
        }
    }

    /// <summary>
    /// Builds the environment overrides a worker is launched with.
    /// </summary>
    /// <param name="deviceIds">Devices the worker may use. Empty leaves the choice to the backend.</param>
    /// <returns>Environment variables to set on the child process.</returns>
    /// <remarks>
    /// Device restriction is applied through the environment rather than a flag because the vendor
    /// runtimes read it at initialization, before any argument is parsed.
    /// </remarks>
    public static IReadOnlyDictionary<string, string> BuildEnvironment(IReadOnlyList<string> deviceIds)
    {
        ArgumentNullException.ThrowIfNull(deviceIds);

        var environment = new Dictionary<string, string>(StringComparer.Ordinal);
        if (deviceIds.Count == 0)
        {
            return environment;
        }

        var cuda = deviceIds
            .Where(id => id.StartsWith("CUDA", StringComparison.OrdinalIgnoreCase))
            .Select(id => id["CUDA".Length..])
            .ToList();

        if (cuda.Count > 0)
        {
            environment["CUDA_VISIBLE_DEVICES"] = string.Join(',', cuda);
        }

        var rocm = deviceIds
            .Where(id => id.StartsWith("ROCm", StringComparison.OrdinalIgnoreCase))
            .Select(id => id["ROCm".Length..])
            .ToList();

        if (rocm.Count > 0)
        {
            environment["HIP_VISIBLE_DEVICES"] = string.Join(',', rocm);
        }

        return environment;
    }

    /// <summary>
    /// Builds the worker-local to host device ID reverse map corresponding to the visibility
    /// environment overrides produced by <see cref="BuildEnvironment"/>.
    /// </summary>
    /// <remarks>
    /// Setting <c>CUDA_VISIBLE_DEVICES=2,0</c> makes the child process see host <c>CUDA2</c> as
    /// <c>CUDA0</c> and host <c>CUDA0</c> as <c>CUDA1</c>. Translating reported IDs back keeps
    /// multi-GPU scheduler accounting keyed by real host devices.
    /// </remarks>
    internal static IReadOnlyDictionary<string, string> BuildDeviceIdMap(IReadOnlyList<string> deviceIds)
    {
        ArgumentNullException.ThrowIfNull(deviceIds);

        var map = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        if (deviceIds.Count == 0)
        {
            return map;
        }

        var cudaIndex = 0;
        var rocmIndex = 0;

        foreach (var id in deviceIds)
        {
            if (id.StartsWith("CUDA", StringComparison.OrdinalIgnoreCase))
            {
                map[string.Create(CultureInfo.InvariantCulture, $"CUDA{cudaIndex}")] = id;
                cudaIndex++;
            }
            else if (id.StartsWith("ROCm", StringComparison.OrdinalIgnoreCase))
            {
                map[string.Create(CultureInfo.InvariantCulture, $"ROCm{rocmIndex}")] = id;
                rocmIndex++;
            }
        }

        return map;
    }
}
