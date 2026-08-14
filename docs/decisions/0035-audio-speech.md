# ADR 0035 — Speech is a separate contract, and audio.cpp is its worker

Status: Proposed. Date: 2026-08-13.

## Context

IndexTTS 2.5 made the missing product surface visible: audio output is not chat with a different
MIME type. It has a voice, a language, optional reference audio, generation controls, encoded audio
and durations; forcing those through `InferenceRequest` and `InferenceEvent.TextDelta` would make
binary output a special case in every protocol renderer.

GGUF does not answer which runtime can execute a model. Current llama.cpp can synthesize
[Qwen3-TTS and PocketTTS](https://github.com/ggml-org/llama.cpp/blob/8e7f22b67ef4667b4ddd50230771287f328cfb3f/tools/tts/README.md),
but through `llama-tts`, not the `llama-server` worker this project supervises. It does not implement
IndexTTS 2.5's complete Wav2Vec2-BERT, codec, GPT, flow-matching and BigVGAN pipeline.

[audio.cpp](https://github.com/0xShug0/audio.cpp) already provides a process-shaped answer: a native
C++/GGML runtime, Windows CPU and CUDA release archives, and an OpenAI-style
`POST /v1/audio/speech` endpoint. Its open [PR #210](https://github.com/0xShug0/audio.cpp/pull/210)
adds IndexTTS 2.5, but no release contains that code yet. The latest released contract that can be
consumed reproducibly is `release-0.5.1`, which already supports Qwen3-TTS.

## Decisions

### D1 — Speech has its own canonical request and result

`SpeechSynthesisRequest` carries text, language, voice, instructions, optional reference audio and
sampling controls. `SpeechSynthesisResult` carries encoded audio plus audio and generation
durations. `WorkerPurpose.Synthesize` and `ModelCapabilities.SpeechSynthesis` are distinct from
`ModelCapabilities.Audio`, which means audio *input* to a chat model.

`IInferenceWorker.SynthesizeAsync` is separate from `InferAsync`: the result is a complete binary
document, not a chat event stream. The facade adapts it to
`Microsoft.Extensions.AI.ITextToSpeechClient`; that interface is currently marked evaluation by
M.E.AI, so the opt-in is isolated in the adapter while the canonical Rodel contract remains stable.

### D2 — audio.cpp is a generic backend, not an IndexTTS special case

`Rodel.Inference.Runtime.AudioCpp` supervises `audiocpp_server` and selects its model graph through
the recorded audio.cpp family (`qwen3_tts` in the first slice). The same runtime can add further
audio.cpp families through acquisition recipes and parity tests without another native backend.

The first admitted model shape is the official Qwen3-TTS Safetensors directory. IndexTTS 2.5 follows
only after audio.cpp publishes it in a release.

### D3 — the source config decides what a directory is

A Qwen TTS repository is considered an audio.cpp package only when:

1. every required root and `speech_tokenizer/` file is present; and
2. the immutable revision's `config.json` says `model_type: qwen3_tts` and a supported
   `tts_model_type`.

Repository names are never used as executable type information. The small config read is bounded to
1 MiB and occurs only after the complete file shape matches.

### D4 — directory presentation is shared, but existing ONNX storage does not move

ONNX Runtime GenAI and audio.cpp both need a directory tree reconstructed from content-addressed
blobs. `ModelDirectory` owns the shared link/copy, traversal validation and whole-file-set identity.

Existing ONNX manifests keep `onnxRoot` and the `models/onnx/` presentation path. audio.cpp uses
`directoryRoot` and `models/directories/`. Generalizing an implementation is not permission to make
already-pulled models disappear.

### D5 — the backend payload is pinned and verified

The adapter implements the `release-0.5.1` server contract and never asks for "latest" while loading
a model. GitHub's release API selects the one CPU or CUDA `balance` archive and supplies the SHA-256
verified by the shared payload layer before extraction.

On Windows x64, CUDA is tried first when `nvcuda.dll` exists and CPU is the terminal fallback.
Failures keep their candidate-specific reasons. The current upstream binaries are unsigned, so the
release digest and the installed `rin-payload.json` record are the available provenance.

### D6 — the native process remains the fault boundary

One `audiocpp_server` child is configured with one model and one purpose. The control plane never
loads audio.cpp or GGML. The process joins the same kill-on-close Windows Job Object used by the
other backends, and stdout and stderr are drained for its whole lifetime.

Requests are serialized in the parent before they reach audio.cpp. A caller that cancels while
queued leaves the active synthesis untouched; cancellation kills the worker only when that caller
owns the one executing request.

The worker binds only `127.0.0.1` on an ephemeral port. Upstream has no bearer-token option, so the
model id is a fresh 256-bit nonce and readiness requires both `/health` and `/v1/models` to echo the
expected backend and nonce. This closes the bind-release-start hijack window. It does not turn the
unpublished loopback port into a separately authenticated security boundary; adding upstream worker
authentication remains desirable.

### D7 — cancellation means process exit

audio.cpp cannot cancel a running native inference call. Abandoning the HTTP request would leave the
GPU busy, so cancellation kills the worker process tree and marks it unhealthy. The next request
loads a fresh worker.

Qwen3-TTS is offline-only in this release. The canonical API and
`ITextToSpeechClient.GetStreamingAudioAsync` therefore produce updates only after the complete WAV
exists; no incremental-audio claim is made.

### D8 — the memory estimate is a lower bound

audio.cpp publishes neither graph allocation sizes nor per-model device memory. File bytes are
reported as an incomplete host-memory lower bound, and the scheduler makes no fit or eviction claim
from it. Worker metrics report process working set and `DeviceMemoryKnown = false`.

### D9 — advertised surfaces are pinned together

The daemon exposes `POST /v1/audio/speech`, the Embedded and Client sessions both return the same
canonical result, and the facade exposes one `ITextToSpeechClient`. `rin run` explicitly refuses a
speech model; `rin show` and `rin fit` understand it; `rin pull` does not recommend a chat command
that will fail.

### D10 — IndexTTS 2.5 waits for a released worker

audio.cpp PR #210 demonstrates the intended future path, including conversion from the official
`.pth` files to an audio.cpp package. It is not merged or released, and its sampling parity remains
under review. Rodel will not compile or redistribute an unmerged commit as a hidden backend.

When an upstream release exists, the next slice will add a pull-time, digest-pinned conversion
recipe. The model's custom bilibili licence and voice-authorisation obligations remain part of that
feature, not something inherited from audio.cpp's Apache-2.0 code licence.

## Measured verification

On Windows with an RTX 4090, the complete production-shaped path was exercised against
`Qwen/Qwen3-TTS-12Hz-0.6B-Base` at commit
`5d83992436eae1d760afd27aff78a71d676296fc`:

- 11 required files, 2.34 GiB, each source digest verified and presented by hard link;
- the `release-0.5.1` CUDA payload fetched and verified from the GitHub release API;
- first synthesis: 2.16 s, 24 kHz mono PCM16 WAV, 6.060 s generation, RTF 2.806;
- warm synthesis: 2.40 s WAV, 0.932 s generation, RTF 0.388;
- stopping the daemon left no `audiocpp_server.exe` process.

The first real request also found a protocol requirement not visible in an in-memory test:
`audiocpp_server`'s ordinary JSON route reads a length-delimited body, while `JsonContent` was sent
chunked and arrived as an empty document (`failed to parse json at byte 0`). The adapter now uses
pre-serialized `StringContent`, and a test pins that `Content-Length` is present.

## Update — 2026-08-13 — `rin speak`

The HTTP and .NET surfaces proved the backend, but made a first listen a three-step ritual: pull,
start a daemon, then compose JSON. `rin speak <model> <text>` is the one-command frontend over the
same `ITextToSpeechClient`; it does not add another worker protocol.

The command first attaches when a running daemon serves that model. With no daemon, or when an
auto-discovered daemon lacks the model, it pulls locally when needed and uses Embedded mode.
An explicit endpoint remains authoritative and never falls back, preserving ADR 0008's one failure
rule. Only a successful model listing that lacks the requested model triggers the auto-discovered
fallback; an authorization or service error remains that error rather than being disguised as local
absence. The health handshake therefore carries available, absent and rejected as three outcomes:
a keyed daemon returning 401 is present, not permission to launch a second engine. `--local` states
the private-worker choice. The three Qwen variants remain one axis rather than three commands:

- Base takes `--reference-audio` / `--voice-ref` and optional `--reference-text`;
- CustomVoice takes `--voice` / `--speaker` and optional style instructions;
- VoiceDesign takes `--instructions` / `--instruct`.

The default output is `speech.wav`, as requested for the lowest-friction listening path. It is
written to a temporary sibling and atomically replaces the old output only after the complete WAV
exists. The sibling is reserved before engine resolution, so a directory or unwritable parent fails
before a model is loaded. This follows audio.cpp
[#21](https://github.com/0xShug0/audio.cpp/issues/21), where batch
output was invisible until all work completed and the fix was immediate, atomic publication.
Playback is explicit `--play`: a command used in a script must not open a GUI application merely
because standard output happens to be a terminal.

The command keeps a spinner visible during cold model loading and CUDA graph warm-up — audio.cpp
[#101](https://github.com/0xShug0/audio.cpp/issues/101) measured a 68–105 second first request on an
RTX 5070 Ti — and prints audio duration, generation wall time and RTF, the metrics requested in
audio.cpp [#169](https://github.com/0xShug0/audio.cpp/issues/169). Sampling controls are exposed
because seed and sampler settings materially changed Qwen voice quality in
[#67](https://github.com/0xShug0/audio.cpp/issues/67). Reference audio stays request-scoped; the CLI
does not invent persisted voice ownership or overwrite semantics, the concern upstream records in
[#173](https://github.com/0xShug0/audio.cpp/issues/173).

Sampler validation happens before scheduler acquisition through one policy owned by the audio.cpp
runtime and called by the daemon, the CLI and the facade's Embedded session. The common ranges mirror
the pinned Qwen parser (`uint32` seed, positive finite temperature and repetition penalty, top-p in
`[0, 1]`, and non-negative top-k). The token ceiling is not baked into the executable: the policy
reads `max_new_tokens` from that model's bounded `generation_config.json`, so a future model can state
a different capacity without a code change.

The real CLI E2E found a facade defect outside speech: a reference with no tag and the same stored
reference rendered as `:latest` resolve to one manifest, but `InferenceEngine` compared their strings
literally and reported the model missing. Availability now compares parsed references with an
omitted tag normalized to `latest`.

Measured with the official 0.6B Base model:

- private `--local`: 3.12 s WAV in 7.00 s, RTF 2.244;
- attached first request: 7.12 s WAV in 7.20 s, RTF 1.011;
- attached warm request: 3.12 s WAV in 1.15 s, RTF 0.368;
- stopping the daemon left no audio.cpp worker process.

Closing gap analysis against audio.cpp's CLI and Qwen warm-bench tests:

- **MISSING-COMMON:** none. The command carries the model-family inputs used by all three Qwen
  variants, the common sampler controls, atomic output and the measurements needed to understand a
  cold request.
- **MISSING-NICHE:** batch files, arbitrary `--request-option`, `do_sample`, subtalker-specific
  controls and partial audio rendering remain upstream-facing diagnostics. Adding them now would
  expose backend internals through a command whose accepted model set is deliberately Qwen-only;
  promote a control only when it has a canonical speech meaning or a measured user case.
- **OK:** voice-id, reference WAV and transcript, language, instructions, seed, temperature, top-p,
  top-k, maximum tokens and repetition penalty map one-for-one through the canonical request to the
  worker. Service reuse, private fallback and worker teardown remain control-plane concerns rather
  than replicas of audio.cpp CLI behavior.

## Update — 2026-08-14 — IndexTTS 2.5 and audio.cpp 0.6

audio.cpp [PR #210](https://github.com/0xShug0/audio.cpp/pull/210) is merged and
`release-0.6` publishes the worker contract. D10's release gate is therefore satisfied, but the
implementation changed two assumptions behind the deferred design.

First, the official `IndexTeam/IndexTTS-2.5` snapshot is not directly loadable by audio.cpp. Its
`.pth` files must be staged through PyTorch and converted by `audiocpp_gguf`; the release binaries
do not include that converter. Conversion is therefore a release-engineering operation, not
something every end-user machine repeats. Rodel builds the converter from the pinned audio.cpp
source, converts the official immutable snapshot once to original-dtype GGUF, validates it against
the official path, and publishes it under `Richasy/IndexTTS-2.5-GGUF`. Runtime machines download
only the resulting standalone file.

Second, a quantized or repackaged model is a derivative under the bilibili Model Use License. A
model repository containing only a GGUF does not meet the obligation to retain the license and
derivative disclaimer. The Rodel package therefore requires:

- an immutable `rin-audio-model.json` whose declared SHA-256 and size match the Hub tree;
- the governing Chinese license, English translation, derivative `NOTICE`, model card and every
  embedded component's third-party license as required model layers;
- `base_model: IndexTeam/IndexTTS-2.5` with a quantized relation;
- explicit `--accept-license` before the first acquisition, recorded in the model manifest.

The Chinese license text governs. It requires separate authorization above 100 million monthly
active users or RMB 100 million annual revenue; the English text's RMB 1 billion figure does not
win that conflict.

No new canonical speech fields are added. IndexTTS uses the existing reference WAV, explicit
language and sampling controls, and maps `Instructions` to upstream `emotion_text`. It rejects a
packaged voice id and reference transcript rather than accepting fields it does not consume.
Language is required as `zh`, `en`, `ja`, `es` or `ar`; upstream's `auto` only distinguishes Han
from non-Han and would silently route Japanese, Spanish and Arabic as English.

This is model-family policy, not one universal sampler rule. IndexTTS requires positive top-k and
top-p while Qwen uses top-k zero as “disabled”; both are validated before scheduler acquisition.
The package declares its own token ceiling instead of compiling one into Rodel.

The payload is also a bundle in v0.6. CPU is one profile archive; CUDA is the profile plus
`audiocpp-windows-cuda-runtime.zip`. Every asset is independently length- and digest-verified,
extracted without overwriting another asset's files, recorded in `rin-payload.json`, and published
as one directory only when the whole set is complete.

This release does not claim parity merely because a WAV exists. audio.cpp
[#99](https://github.com/0xShug0/audio.cpp/issues/99) records incomplete number, percentage,
fraction and date normalization; PR #210 leaves a Japanese repetition-penalty question open; and
official [#759](https://github.com/index-tts/index-tts/issues/759) reports regressions in timbre,
emotion and prosody against 2.0. The acceptance gate includes multilingual ASR, speaker similarity,
emotion, long text and listening checks against the official Python path. Until a portable
normalizer exists, IndexTTS requests containing digits, percentages or fraction notation are
refused with a request error telling the caller to spell them out; a valid WAV saying the wrong
thing is not graceful degradation.

### Measured update

The release path was run end to end rather than inferred from upstream:

- `Richasy/IndexTTS-2.5-GGUF@d7a0a5b4` is public, declares the quantized base relation, and
  distributes the governing Chinese license, English translation and all embedded-weight licenses;
- the 7,885,093,568-byte artifact has SHA-256
  `07e9bfe77bd42b6e67b8e5a39b365635f7198951281990cb49f322ef546cb9b4`;
- all 3,790 tensor names, types, shapes and raw bytes match audio.cpp's published original-dtype
  artifact; only embedded model-spec JSON key order differs;
- refusing the license wrote zero model files; accepting it stored twelve verified layers and the
  acceptance, original source and converter revisions;
- the fresh twelve-layer package generated 4.67 seconds of 22.05 kHz mono PCM16 audio on CUDA in
  2.00 seconds (RTF 0.428), then left no worker process;
- the CUDA payload record contains the profile and runtime assets, and the server has all three
  required CUDA DLLs beside it;
- CUDA generated 2.71 seconds of Chinese PCM16 mono audio at 22.05 kHz in 1.89 seconds (RTF 0.699);
- a warm attached request reached RTF 0.452 while its local store path deliberately named a file;
- 6,300 English characters generated 265.01 seconds in 52.60 seconds (RTF 0.198);
- with language carried explicitly in `options`, Whisper large-v3-turbo matched zh/en/es exactly,
  with ar at 0.947 and ja at 0.909 normalized character similarity;
- private and daemon shutdown both left no `audiocpp_server.exe`.

One live failure changed the downloader. An un-ranged Xet request waited more than twenty minutes
without a first byte, while `Range: bytes=0-` began streaming within seconds. First transfer and
resume now use the same range path; servers that ignore it and return 200 still take the existing
safe restart branch.

## Consequences

- Speech models share residency, crash recovery, provenance and Embedded/Client behaviour with the
  existing backends.
- The first model download is large and explicit; neither an HTTP request nor the SDK downloads one.
- Adding another audio.cpp family is not automatic. Its source shape, request mapping, licence and
  output quality each need a producer and a parity test.
- A future audio.cpp protocol change requires an explicit payload-version update and refreshed
  contract snapshots rather than silently changing every installed machine.
