# Roadmap

What this project does, what using it feels like, and the order things get built.

## Positioning

Rodel.Inference is not an inference engine. It is the **operating layer for local models**: engines
(llama.cpp, ONNX Runtime GenAI and audio.cpp) are replaceable drivers, and the product is the
scheduling, distribution, protocol and governance above them.

## Capability layers

```
L4  SDK          NuGet core package · Embedded/Client modes · IChatClient adapters
L3  Windows      Service · Job Objects · ETW · tray · signed backend packs · enterprise networking
L2  Governance   Content-addressed store · HF + ModelScope · provenance · licence and gating records
L1  Service      Control plane · scheduler · OpenAI + Anthropic protocols · CLI
L0  Engine       Worker supervision · hardware probing · memory estimation · payload resolution
```

L0 and L1 are the parts competitors do poorly. L2 and L3 are the parts they do not attempt. L4 is
the part their architecture cannot deliver.

## Experience principles

### 1. The plan is visible

Loading decisions are shown, not hidden. A user should never have to guess why a model is slow or
where it was placed.

```
> rin run qwen3.6:27b

  Hardware
    NVIDIA RTX 4070 Laptop · 8.0 GB (7.2 GB free) · CUDA 13.3
  Backend
    llama.cpp b10107 win-cuda-13.3-x64 ... 138 MB  [██████] 42s
  Model
    qwen3.6:27b → hf:unsloth/Qwen3.6-27B-GGUF @ 35d9865 · IQ4_NL · 15.0 GB · Apache-2.0
    base: Qwen/Qwen3.6-27B (terminal) · quantized by unsloth
    downloading ... [██████] 8m21s  ·  sha256 verified
  Plan
    48/62 layers → CUDA0, 14 layers → CPU · ctx 8192 · KV f16
    weights 15.0 GB + KV 1.4 GB + compute 0.4 GB · 7.0 GB on device, 9.8 GB host
  Worker ready in 6.4s

>>>
```

Provenance is part of the display: the immutable revision, the terminal base model, the quantizer
and the licence, so the user can see exactly what is about to run.

### 2. When it does not fit, offer options

The scheduler already computes exact footprints. Exposing that as advice costs almost nothing and
replaces the single worst moment in every competing tool.

```
  Plan
    ✗ Needs 9.1 GB, only 7.2 GB free on CUDA0

  What you can do
    rin run qwen3.6:9b --ctx 4096        →  7.0 GB   fits
    rin run qwen3.6:9b:Q4_K_S            →  6.4 GB   fits, slightly lower quality
    rin run qwen3.6:9b --gpu-layers 28   →  6.8 GB   fits, ~40% slower
```

### 3. Tell the user what their machine can do

The hardest question for a newcomer is not installation, it is which model to choose.

```
> rin doctor

  CPU    Ryzen 9 7940HS · 16 threads · AVX-512
  RAM    32 GB (19 GB free)
  GPU    RTX 4070 Laptop · 8 GB · CUDA 13.3 ✓  Vulkan ✓
  NPU    AMD XDNA 2 · not usable yet (ONNX backend not installed)
  Source hf 412 ms · ms 89 ms → using ModelScope

  Comfortable on this machine
    qwen3.6:9b      Q4_K_M   6.1 GB   full GPU     ~48 tok/s
    qwen3.6:4b      Q4_K_M   3.8 GB   full GPU     ~85 tok/s
    qwen3.6:27b     IQ4_NL    15 GB   partial      ~11 tok/s

  ⚠ Model index is 3 days old.
```

Ordering is by fit, never by merit — see [ADR 0002 D2](decisions/0002-model-knowledge.md).

## Getting started

### For someone who wants a local model

```powershell
winget install Richasy.RodelInference
rin run qwen3.6:4b
```

The installer bundles the CPU backend, around 17 MB, so any machine can hold a conversation
immediately. Accelerator backends are fetched on demand. This is a deliberate trade against Ollama's
several-hundred-megabyte installer: a small install and an always-current backend, at the cost of one
download on first accelerated use.

### For a .NET developer

```csharp
await using var engine = await InferenceEngine.CreateAsync();

IChatClient chat = await engine.GetChatClientAsync("qwen3.6:4b");

await foreach (var update in chat.GetStreamingResponseAsync("Hello"))
    Console.Write(update.Text);
```

`CreateAsync` attaches to a running service if there is one, and otherwise hosts the engine in the
calling process. The mode is transparent:

| Situation | Mode | Behaviour |
|---|---|---|
| Desktop app, no service installed | Embedded | Control plane in-process, worker as a child process |
| Service installed | Client | Attaches; the model is loaded once |
| Several apps running at once | Client | They share one resident copy instead of one each |

The last row is the point. Two applications open at the same time should not each hold their own
copy of an 8B model. Ollama's architecture cannot offer embedded mode; an in-process binding cannot
offer client mode.

## Milestones

| Milestone | Contents | Done when |
|---|---|---|
| **M1 One working path** | Source adapters, structural filter, model store, payload resolution, worker supervision, canonical stream, `rin run` | A clean machine reaches a conversation with one command |
| **M2 A service** | Scheduler (estimation, residency, keep-alive, eviction, OOM retry), OpenAI Chat Completions and Embeddings, `serve`/`ps`/`list`/`pull`/`rm` | Any OpenAI-compatible client can be pointed at it |
| **M3 The NuGet package** | Embedded and Client modes, `IChatClient`/`IEmbeddingGenerator` adapters | A WinUI app holds a local conversation by adding one package |
| **M4 Windows citizenship** | Service hosting, Job Objects, ETW, tray, signed backend packs, proxies and private CAs | Deployable in a managed environment |
| **M5 Protocols and more backends** | Anthropic Messages, OpenAI Responses, ONNX Runtime GenAI, audio.cpp speech synthesis | Text, embeddings, reranking and speech share one scheduler and SDK |
| **M6 Governance** | Provenance auditing, gated-model acceptance records, policy | Model usage is auditable |

M1 to M3 make it usable. M4 to M6 are what the alternatives do not do.

## Open questions

- **Model namespace.** Short names such as `qwen3.6:27b` need to resolve to a registry repository.
  Current direction: a curated alias layer *plus* always-available fully qualified references
  (`hf:owner/repo:quant`, `ms:owner/repo:quant`), so the alias layer is a convenience and never a
  gate.
- **Ollama store interoperability.** Reading `~/.ollama/models` would let existing users migrate for
  free. Current direction: import by reference only — index what is there without taking ownership
  of the layout.
