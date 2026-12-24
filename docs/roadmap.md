# Direction and validation boundaries

Rodel.Inference is the operating layer for local models in .NET applications. Native engines are
replaceable workers; storage, lifecycle, scheduling, protocols and governance belong to the C# layer.
The project is preview software distributed through GitHub Releases, NuGet, and source builds — not
a promise of every model or accelerator working on every machine. The [README](../README.md) is the
repository entry point, and [rin.richasy.net](https://rin.richasy.net/docs/) (source in
[`website/`](../website/README.md)) is the canonical user guide.

## Implemented foundation

- Verified Hugging Face and ModelScope acquisition, resumable transfers, immutable blobs and
  source/license provenance, with atomic publication coordinated against garbage collection.
- Memory planning, measured allocations, worker reuse, keep-alive, unload, bounded recovery and
  crash backoff.
- OpenAI Chat Completions, Responses, Embeddings and Audio Speech; Anthropic Messages; documented
  reranking routes and canonical streaming events.
- Embedded and Client SDK modes through Microsoft.Extensions.AI, with explicit local GGUF bindings.
- llama.cpp generation/embedding/reranking, a CUDA-first ONNX Runtime GenAI generation worker, and
  audio.cpp speech synthesis for documented model families.
- Windows Service integration, process-tree lifetime supervision, diagnostics and an optional tray.
- Explicit FP8/speculative/MTP/MoE cache settings where the model and backend support them.

See [architecture decisions](decisions/) and the [source map](source-tree.md) for ownership.
Detailed usage and restrictions belong to the bilingual [user guide](https://rin.richasy.net/docs/)
(source in [`website/`](../website/README.md)).

## Current boundaries

- Windows x64 is the primary validation target. A portable managed build is not a certification of
  all native backends, accelerators or operating systems.
- Advanced decoding is opt-in. Some trained draft/head combinations have contract coverage only;
  advanced memory plans report incomplete lower bounds rather than claiming a fit verdict.
- The packaged ONNX generation worker currently targets Windows x64. NPU availability is not implied.
- Backend payload integrity and worker isolation are implemented; they are not code signing or a
  security sandbox for arbitrary native binaries and model files.
- Model weights and voice recordings have separate rights and terms. Provenance records do not
  grant those rights.
- Repository CI validates local NativeAOT binaries and isolated 7-package local-feed consumers;
  public GitHub Releases and NuGet preview packages are published separately, and native
  availability still depends on the target OS, driver, and accelerator.

## Follow-up areas

Prioritize demonstrated user needs and measured failures: representative model/backend validation,
advanced placement planning, additional deployment targets and release automation. Other ngram
algorithms and llama.cpp-native TTS remain separate features. Do not automatically enable an
optimization from its acceptance rate or infer model compatibility from one GGUF header.

Qualified references remain the executable model namespace; short discovery names do not become
an alias registry. Keep lifecycle work in the shared core, protocol rendering above canonical events,
and native inference outside the control plane.
