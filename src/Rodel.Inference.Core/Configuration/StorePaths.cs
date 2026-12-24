// Copyright (c) Richasy.
// Licensed under the MIT License. See LICENSE in the repository root.

using System.Text.Json;
using System.Text.Json.Serialization;

namespace Rodel.Inference.Core;

/// <summary>Where a resolved path came from.</summary>
public enum PathOrigin
{
    /// <summary>Nothing configured it; the built-in default applies.</summary>
    Default,

    /// <summary>A configuration file set it.</summary>
    ConfigurationFile,

    /// <summary>An environment variable set it.</summary>
    Environment,

    /// <summary>A command-line argument set it.</summary>
    CommandLine,
}

/// <summary>A resolved path and the reason it has that value.</summary>
/// <param name="Path">The absolute path.</param>
/// <param name="Origin">What decided it.</param>
/// <param name="Source">A human-readable description of the origin, such as the variable name.</param>
public sealed record ResolvedPath(string Path, PathOrigin Origin, string Source)
{
    /// <inheritdoc />
    public override string ToString() =>
        Origin is PathOrigin.Default ? Path : $"{Path} (from {Source})";
}

/// <summary>On-disk settings.</summary>
public sealed record StoreConfiguration
{
    /// <summary>Where models are stored.</summary>
    [JsonPropertyName("modelsPath")]
    public string? ModelsPath { get; init; }

    /// <summary>Where llama.cpp payloads are installed.</summary>
    [JsonPropertyName("runtimesPath")]
    public string? RuntimesPath { get; init; }

    /// <summary>
    /// Where the Hugging Face Hub is reached, when it is not the public hub.
    /// </summary>
    /// <remarks>
    /// In the file as well as in <c>HF_ENDPOINT</c> for the reason the paths are: a service runs as
    /// another account and never sees a variable exported into somebody's shell.
    /// </remarks>
    [JsonPropertyName("huggingFaceEndpoint")]
    public string? HuggingFaceEndpoint { get; init; }

    /// <summary>
    /// Where the published model index is fetched from, when it is not the default release asset.
    /// </summary>
    /// <remarks>
    /// In the file only. Unlike <c>HF_ENDPOINT</c> there is no variable users already have set for
    /// this, so an environment tier would be a name that has to be discovered before it can be
    /// used — and the file is the tier that survives a service running as another account.
    /// </remarks>
    [JsonPropertyName("modelIndexEndpoint")]
    public string? ModelIndexEndpoint { get; init; }

    /// <summary>
    /// The llama.cpp build to use, for example <c>b10176</c>. Null uses whatever is installed.
    /// </summary>
    /// <remarks>
    /// In the file only, for the reason <see cref="ModelIndexEndpoint"/> is: there is no variable
    /// users already have set for this, so an environment tier would be a name that has to be
    /// discovered before it can be used — and the file is the tier a service running as another
    /// account can still read.
    /// </remarks>
    [JsonPropertyName("llamaCppBuild")]
    public string? LlamaCppBuild { get; init; }

    /// <summary>
    /// The accelerator variant to use, for example <c>cuda-12.4</c>, <c>vulkan</c> or <c>cpu</c>.
    /// Null resolves it from the accelerators this machine reports.
    /// </summary>
    /// <remarks>
    /// A third setting rather than a value <see cref="LlamaCppBuild"/> could also hold, because a
    /// build pin and a variant have different lifetimes: a pin is held until an upstream regression
    /// is fixed, while "this machine needs the older CUDA archive" stays true across every build.
    /// Spelling them as one token would freeze the build in order to state the variant.
    /// </remarks>
    [JsonPropertyName("llamaCppVariant")]
    public string? LlamaCppVariant { get; init; }

    /// <summary>
    /// A directory holding a locally compiled <c>llama-server</c>, used instead of any download.
    /// </summary>
    /// <remarks>
    /// Deliberately a second setting rather than a value <see cref="LlamaCppBuild"/> could also
    /// hold. A build tag and a path fail differently and are remedied differently — a pinned build
    /// that is absent can be downloaded, a path that is absent cannot — so they cannot share one
    /// error. They are also verified differently: a downloaded archive has a digest the release API
    /// published (ADR 0012), and a directory somebody compiled has nothing to compare against.
    /// </remarks>
    [JsonPropertyName("llamaCppPath")]
    public string? LlamaCppPath { get; init; }
}

[JsonSourceGenerationOptions(WriteIndented = true)]
[JsonSerializable(typeof(StoreConfiguration))]
internal sealed partial class ConfigurationJsonContext : JsonSerializerContext;

/// <summary>
/// Decides where models and runtime payloads live.
/// </summary>
/// <remarks>
/// <para>
/// Storage location is the single most reported configuration problem in comparable projects. On
/// ollama/ollama, 35 issues name <c>OLLAMA_MODELS</c> in their title alone and a further 18 concern
/// the models directory. Reading them, four failure modes recur, and each one shapes a decision
/// here.
/// </para>
/// <para>
/// <b>The daemon does not see the user's environment.</b> A person exports the variable in their
/// shell, the service runs as another account, and the setting is silently ignored — ollama
/// <a href="https://github.com/ollama/ollama/issues/1560">#1560</a> (macOS app),
/// <a href="https://github.com/ollama/ollama/issues/9877">#9877</a>, and llama.cpp
/// <a href="https://github.com/ggml-org/llama.cpp/issues/20952">#20952</a> for the same problem
/// under systemd. An environment variable alone is therefore not a sufficient mechanism: a
/// configuration file, which any account can read, is the one that survives a service context.
/// </para>
/// <para>
/// <b>A directory that cannot be created kills the process.</b> ollama
/// <a href="https://github.com/ollama/ollama/issues/2147">#2147</a> shows a service crash-looping
/// on <c>mkdir … permission denied</c>, restart counter at 151. Writability is therefore checked
/// during resolution and reported as a diagnosis, not as a fatal error at first use.
/// </para>
/// <para>
/// <b>Nobody can tell which setting won.</b> ollama
/// <a href="https://github.com/ollama/ollama/issues/14347">#14347</a> is titled "How is one
/// supposed to change models directory now?" — a user who did everything right and had no way to
/// see why it had no effect. Every resolved path therefore carries its origin, and the CLI prints
/// it.
/// </para>
/// <para>
/// <b>Non-ASCII paths break the native child.</b> ollama
/// <a href="https://github.com/ollama/ollama/issues/5329">#5329</a>: multimodal models fail to load
/// when the path contains unicode characters on Windows. A path that would hit this is flagged
/// while it can still be changed, rather than surfacing later as an unexplained load failure.
/// </para>
/// <para>
/// There is deliberately no environment variable that moves both paths at once. One existed, and it
/// caused the only precedence defect this file has had: being a <em>root</em> rather than a path, it
/// did not fit the resolution chain, so it silently ranked below the configuration file while the
/// CLI advertised the opposite. It also bought nothing that setting both variables does not, and it
/// forced a "specificity within a layer" rule that existed solely to disambiguate it. Moving
/// everything at once is now a write-time convenience — <c>rin config set --home</c> — which expands
/// to two concrete paths and never participates in resolution.
/// </para>
/// </remarks>
public sealed class StorePaths
{
    private const string ModelsVariable = "RODEL_INFERENCE_MODELS";
    private const string RuntimesVariable = "RODEL_INFERENCE_RUNTIMES";

    /// <summary>The subdirectory llama.cpp payloads live in, under the runtimes root.</summary>
    private const string LlamaCppDirectory = "llama";

    /// <summary>The subdirectory ONNX Runtime payloads live in, under the runtimes root.</summary>
    private const string OnnxDirectory = "onnx";

    /// <summary>The subdirectory audio.cpp payloads live in, under the runtimes root.</summary>
    private const string AudioCppDirectory = "audio.cpp";

    private StorePaths(ResolvedPath models, ResolvedPath runtimes, string configurationPath)
    {
        Models = models;
        Runtimes = runtimes;
        ConfigurationPath = configurationPath;
    }

    /// <summary>Where models are stored.</summary>
    public ResolvedPath Models { get; }

    /// <summary>Where backend payloads are installed.</summary>
    /// <remarks>
    /// The root, not a backend's own directory. Each backend takes a named subdirectory of it — see
    /// <see cref="LlamaCppPayloads"/> and <see cref="OnnxPayloads"/> — so two backends' native
    /// payloads can coexist without a second configurable location, which would be a second answer
    /// to a question that already has one.
    /// </remarks>
    public ResolvedPath Runtimes { get; }

    /// <summary>Where llama.cpp payloads are installed.</summary>
    /// <remarks>
    /// Composed here rather than at each call site. The default resolves to the same directory this
    /// has always used, so an existing installation is found unchanged.
    /// </remarks>
    public string LlamaCppPayloads => Path.Combine(Runtimes.Path, LlamaCppDirectory);

    /// <summary>Where ONNX Runtime payloads are installed.</summary>
    public string OnnxPayloads => Path.Combine(Runtimes.Path, OnnxDirectory);

    /// <summary>Where audio.cpp payloads are installed.</summary>
    public string AudioCppPayloads => Path.Combine(Runtimes.Path, AudioCppDirectory);

    /// <summary>Where the configuration file is read from and written to.</summary>
    public string ConfigurationPath { get; }

    /// <summary>The default root, used when nothing overrides it.</summary>
    /// <remarks>
    /// Local application data rather than the roaming profile: these are caches measured in
    /// gigabytes, and roaming them across machines would be actively harmful.
    /// </remarks>
    public static string DefaultRoot => Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
        "Rodel.Inference");

    /// <summary>The configuration file location.</summary>
    /// <remarks>
    /// Deliberately not under the models directory: it has to be findable before that directory is
    /// known, and it must stay put when the models move.
    /// </remarks>
    public static string DefaultConfigurationPath => Path.Combine(DefaultRoot, "config.json");

    /// <summary>
    /// Resolves both paths.
    /// </summary>
    /// <param name="modelsOverride">A command-line models path, if given.</param>
    /// <param name="runtimesOverride">A command-line runtimes path, if given.</param>
    /// <param name="configuration">Settings read from disk, if any.</param>
    /// <param name="environment">Environment lookup; defaults to the process environment.</param>
    /// <returns>The resolved paths and their origins.</returns>
    /// <remarks>
    /// One rule: the more immediate the source, the higher the priority. Command line beats
    /// environment beats configuration file beats default.
    /// <para>
    /// Models and runtimes resolve independently because they have opposite characteristics: models
    /// are tens of gigabytes of cold data that belong on a large disk, while payloads are tens of
    /// megabytes read on every launch. Forcing them to share a root serves neither, and a
    /// configuration file that sets only one leaves the other free to follow its own variable.
    /// </para>
    /// </remarks>
    public static StorePaths Resolve(
        string? modelsOverride = null,
        string? runtimesOverride = null,
        StoreConfiguration? configuration = null,
        Func<string, string?>? environment = null)
    {
        var lookup = environment ?? Environment.GetEnvironmentVariable;

        var models = FirstConfigured(
            (modelsOverride, PathOrigin.CommandLine, "--models-dir"),
            (lookup(ModelsVariable), PathOrigin.Environment, ModelsVariable),
            (configuration?.ModelsPath, PathOrigin.ConfigurationFile, "config.json"),
            (Path.Combine(DefaultRoot, "models"), PathOrigin.Default, "default"));

        var runtimes = FirstConfigured(
            (runtimesOverride, PathOrigin.CommandLine, "--runtimes-dir"),
            (lookup(RuntimesVariable), PathOrigin.Environment, RuntimesVariable),
            (configuration?.RuntimesPath, PathOrigin.ConfigurationFile, "config.json"),
            (Path.Combine(DefaultRoot, "runtimes"), PathOrigin.Default, "default"));

        return new StorePaths(models, runtimes, DefaultConfigurationPath);
    }

    /// <summary>
    /// Expands a single root into the two concrete paths it implies.
    /// </summary>
    /// <param name="root">The directory to place everything under.</param>
    /// <returns>Configuration naming both paths explicitly.</returns>
    /// <remarks>
    /// This is what replaced the "move everything" environment variable. Expanding at write time
    /// keeps the convenience while leaving resolution with one entry per path, so there is nothing
    /// for a general setting and a specific one to disagree about at run time.
    /// </remarks>
    public static StoreConfiguration ExpandHome(string root)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(root);

        var full = Path.GetFullPath(root);
        return new StoreConfiguration
        {
            ModelsPath = Path.Combine(full, "models"),
            RuntimesPath = Path.Combine(full, "runtimes"),
        };
    }

    /// <summary>
    /// Reads settings from disk.
    /// </summary>
    /// <param name="path">The configuration file; defaults to <see cref="DefaultConfigurationPath"/>.</param>
    /// <param name="cancellationToken">Cancels the read.</param>
    /// <returns>The settings, or null when the file is absent or unreadable.</returns>
    /// <remarks>
    /// A malformed file yields null rather than throwing. Refusing to start because of a stray
    /// comma would be a worse outcome than falling back to defaults and saying so.
    /// </remarks>
    public static async ValueTask<StoreConfiguration?> LoadConfigurationAsync(
        string? path = null,
        CancellationToken cancellationToken = default)
    {
        path ??= DefaultConfigurationPath;

        if (!File.Exists(path))
        {
            return null;
        }

        try
        {
            await using var file = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);
            return await JsonSerializer
                .DeserializeAsync(file, ConfigurationJsonContext.Default.StoreConfiguration, cancellationToken)
                .ConfigureAwait(false);
        }
        catch (Exception ex) when (ex is JsonException or IOException or UnauthorizedAccessException)
        {
            return null;
        }
    }

    /// <summary>
    /// Writes settings to disk.
    /// </summary>
    /// <param name="configuration">The settings to persist.</param>
    /// <param name="path">The configuration file; defaults to <see cref="DefaultConfigurationPath"/>.</param>
    /// <param name="cancellationToken">Cancels the write.</param>
    public static async ValueTask SaveConfigurationAsync(
        StoreConfiguration configuration,
        string? path = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(configuration);

        path ??= DefaultConfigurationPath;
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);

        var temporary = path + ".tmp";
        await using (var file = new FileStream(temporary, FileMode.Create, FileAccess.Write, FileShare.None))
        {
            await JsonSerializer
                .SerializeAsync(file, configuration, ConfigurationJsonContext.Default.StoreConfiguration, cancellationToken)
                .ConfigureAwait(false);
        }

        File.Move(temporary, path, overwrite: true);
    }

    /// <summary>
    /// Checks whether a directory can be read.
    /// </summary>
    /// <param name="path">The directory to check.</param>
    /// <returns>Null when readable, otherwise a description of the problem.</returns>
    /// <remarks>
    /// The right question for a daemon, which serves what is already in the store and never pulls
    /// into it. Asking whether the directory is <em>writable</em> instead is not a stricter version
    /// of the same check — it is a different one, and it fails for a correctly configured
    /// least-privilege service account that was deliberately granted read and nothing more.
    /// </remarks>
    public static string? CheckReadable(string path)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);

        if (!Directory.Exists(path))
        {
            return "the directory does not exist";
        }

        try
        {
            // Enumerating is the operation that actually needs the permission; testing for
            // existence alone succeeds on a directory this account cannot open.
            _ = Directory.EnumerateFileSystemEntries(path).Take(1).Count();
            return null;
        }
        catch (UnauthorizedAccessException)
        {
            return "permission denied";
        }
        catch (IOException ex)
        {
            return ex.Message;
        }
    }

    /// <summary>
    /// Checks whether a directory can actually be written to.
    /// </summary>
    /// <param name="path">The directory to check.</param>
    /// <returns>Null when writable, otherwise a description of the problem.</returns>
    /// <remarks>
    /// Creating the directory and writing a probe file is the only reliable test — an existing
    /// directory can still be unwritable by this account, which is exactly the service-context case
    /// that crash-looped ollama #2147.
    /// </remarks>
    public static string? CheckWritable(string path)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);

        try
        {
            Directory.CreateDirectory(path);

            var probe = Path.Combine(path, $".write-probe-{Environment.ProcessId}");
            File.WriteAllText(probe, string.Empty);
            File.Delete(probe);

            return null;
        }
        catch (UnauthorizedAccessException)
        {
            return "permission denied";
        }
        catch (DirectoryNotFoundException)
        {
            return "the parent directory does not exist";
        }
        catch (IOException ex)
        {
            return ex.Message;
        }
    }

    /// <summary>
    /// Reports whether a path is likely to break the native worker.
    /// </summary>
    /// <param name="path">The path to inspect.</param>
    /// <returns>Null when the path is safe, otherwise a description of the risk.</returns>
    /// <remarks>
    /// Flagged rather than rejected: the failure it predicts is real but not certain, and refusing
    /// a path the user deliberately chose would be worse than warning about it.
    /// </remarks>
    public static string? CheckNativeSafety(string path)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);

        foreach (var c in path)
        {
            if (c > 127)
            {
                return $"contains the non-ASCII character '{c}', which has broken multimodal model "
                    + "loading in the upstream worker on Windows";
            }
        }

        return null;
    }

    /// <summary>
    /// Returns the first candidate that was actually configured.
    /// </summary>
    /// <param name="candidates">Candidates in descending precedence; the last must always have a value.</param>
    /// <returns>The winning path and why it won.</returns>
    /// <remarks>
    /// Expressing precedence as one ordered list, rather than nested fallbacks, is deliberate: an
    /// earlier shape treated a general "home" setting as a fallback root instead of an entry in its
    /// layer, which silently placed it below the configuration file while the CLI advertised the
    /// opposite. A single list cannot disagree with itself.
    /// </remarks>
    private static ResolvedPath FirstConfigured(
        params (string? Value, PathOrigin Origin, string Source)[] candidates)
    {
        foreach (var (value, origin, source) in candidates)
        {
            if (!string.IsNullOrWhiteSpace(value))
            {
                return new ResolvedPath(Path.GetFullPath(value), origin, source);
            }
        }

        throw new InvalidOperationException("No storage path candidate was configured.");
    }
}
