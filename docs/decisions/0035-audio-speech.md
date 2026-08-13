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

## Consequences

- Speech models share residency, crash recovery, provenance and Embedded/Client behaviour with the
  existing backends.
- The first model download is large and explicit; neither an HTTP request nor the SDK downloads one.
- Adding another audio.cpp family is not automatic. Its source shape, request mapping, licence and
  output quality each need a producer and a parity test.
- A future audio.cpp protocol change requires an explicit payload-version update and refreshed
  contract snapshots rather than silently changing every installed machine.
