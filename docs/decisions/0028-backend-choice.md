# ADR 0028 — A backend is a build and a variant, and only one of them was choosable

- **Status:** Accepted
- **Date:** 2026-07-30
- **Context:** A payload's identity is two-dimensional — on disk it is `b10182-win-cuda-13.3-x64` —
  but `rin backend use` pinned only the build. The variant came from a hard-coded preference order
  walked until something enumerated a device, with no way to state one, no way to see what was
  published, and one archive that could never be selected at all (issue #47).

---

## D0 — The variant is its own setting, because it outlives a build pin

**Decision.** `llamaCppVariant` is a third setting beside `llamaCppBuild` and `llamaCppPath`, set by
`rin backend use --variant <token>`, and cleared with the others by `--latest`.

**Rationale.** They are stated together and they expire apart. A build pin exists to survive an
upstream regression and is released when one is fixed — that is what ADR 0025 built it for. "This
machine needs the older CUDA archive" is a fact about the hardware and its driver, and it stays true
across every build after it.

Spelling them as one token — `rin backend use b10182-win-cuda-12.4-x64` — reads naturally and is
wrong for exactly that reason: it would freeze the build in order to state the variant, so anybody
who needed a variant would stop receiving upstream builds as a side effect they did not ask for.

**A stated variant is used verbatim, with no fallback.** `ResolveVariant` returns one candidate
rather than a list ending in CPU. That is ADR 0025's rule for a stated build, and the reason is the
same: the walk to the next candidate is precisely what somebody choosing a variant is trying to
stop. ollama's `OLLAMA_LLM_LIBRARY` is the counter-example — an unmatched value is skipped behind a
`slog.Debug` and produces a CPU run nothing announces.

---

## D1 — Issue #47 is answered by offering both CUDA archives, not by reading the driver

**Decision.** `cuda-12.4` joins the automatic candidate list directly after `cuda-13.3`. The
`cudaVersion` parameter, which no caller ever passed, is deleted.

**Rationale.** The parameter was dead — `ResolveCudaBackend(null)` always answered `cuda-13.3` — and
the issue proposed to fix it by detecting the driver's CUDA version. **That contradicts an accepted
decision and would still answer wrongly.**

ADR 0016 D4 already rejected it, in these words: *"It would mean a table mapping driver versions to
CUDA versions, maintained by hand, for every vendor — a compiled-in fact that goes stale, which ADR
0002 D0 rejects."*

And the detection would be wrong where it matters most. In llama.cpp
[#25909](https://github.com/ggml-org/llama.cpp/issues/25909) and ollama
[#16415](https://github.com/ollama/ollama/issues/16415), a GTX 1060 / 1070 Ti sits behind driver
**582.66 — fully capable of CUDA 13**. Reading the driver picks `cuda-13.3`, and that is the
disaster: upstream's Windows prebuilt carries no `sm_61` kernels, so the card runs JIT-compiled PTX
at **34 → 5 tokens per second**. The driver is new and the GPU is old, and a driver-version table
cannot see the difference.

So the answer is in two halves, and neither needs a table:

- **Automatic.** Both archives are candidates. A driver below R580 makes `cuda-13.3` enumerate no
  devices at all — measured in ADR 0016 D3a on a Quadro P620 — and the existing behavioural fallback
  now finds a CUDA build instead of falling past every one of them to Vulkan or the CPU.
- **Stated.** `--variant` covers what no probe can reach: a current driver with an old GPU, a vendor
  backend that regressed, the OpenVINO and OpenCL archives that are published and were never in the
  accelerator enum, and a plain preference.

**Cost.** One extra candidate on a machine where the first already works, which is a directory
listing, not a download.

---

## D2 — What is published is read from the release, never compiled in

**Decision.** `rin backend ls --available` lists the variants the newest release actually carries,
parsed from its asset names.

**Rationale.** There was no way to find out what `--variant` accepts. ollama has the same setting
and the same hole, which is [#3891](https://github.com/ollama/ollama/issues/3891) — somebody who
wanted to force a backend and could not discover the strings. LM Studio
[#2089](https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues/2089) is the same request for an
inventory.

A compiled-in list would go stale, and demonstrably: at b10182 the OpenVINO archive is
`openvino-2026.2.1`, a token carrying a vendor version that moves. So `--variant` validates shape
only, and a token naming nothing fails loudly at the fetch.

The parser is the inverse of the one that builds an asset name, and a test round-trips every real
b10182 asset through both. It rejects `cudart-llama-bin-…`, which redistributes the CUDA runtime
rather than a server — read as a payload it would offer a 372 MB download that cannot run a model.

---

## D3 — `use` fetches, so a bad choice fails while somebody is looking

**Decision.** `rin backend use` saves the setting and then obtains the payload, reporting the
failure and the undo when it cannot.

**Rationale.** Previously it wrote a setting and said the payload would arrive at the next model
load. That defers the only step that can fail — a build that published no matching asset, a variant
that does not exist, a machine that cannot reach GitHub — to a moment when the person who chose it
has moved on, and it presents as a model failing to run.

Measured on this machine, and this is why it is worth doing: the first `--variant cpu` failed with
`Access to the path '…b10184-win-cpu-x64.partial' is denied` — anti-virus holding the staging
directory — and the second succeeded. Under the old behaviour that would have surfaced as an
unexplained load failure later.

---

## D4 — A picker is allowed here, because this command is not on an automatic path

**Decision.** `rin backend use` with nothing stated shows a `SelectionPrompt` when the terminal can
draw one, and otherwise prints the same list and exits 2 naming `--variant`.

**Rationale.** This repository has two standing rules against prompting — ADR 0014 will not prompt
to resolve a model name, ADR 0010 will not ask which worker to use — and both are about *automatic*
paths that may be scripted or reached from the SDK, which can never answer a question. `rin backend`
is a management command a person invokes deliberately, which is the category where `gh`, `rustup`
and `npm init` all prompt.

What carries over is the shape of the refusal, and it is the whole safeguard: **every prompt has a
flag that does the same thing, and a terminal that cannot prompt gets the list rather than the
question.** podman's failure was not that it prompted, but that prompting was the only route — which
broke in tmux and VS Code ([#16629](https://github.com/containers/podman/issues/16629)), in a
non-interactive shell ([#11489](https://github.com/containers/podman/issues/11489)) and for API
clients ([#12320](https://github.com/containers/podman/issues/12320)). The gate follows `gh`'s
`CanPrompt`: both streams a terminal, and Spectre's own interactivity capability.

**Measured before being relied on.** `SelectionPrompt` and `Confirm` publish under NativeAOT with
**zero IL warnings** in a 4.04 MB probe binary — the ban in this repository is on
`Spectre.Console.Cli`, a different package. On a non-interactive terminal the prompt **throws**
rather than hanging, which is better than podman and still not something to show a user, so it is
never reached without the gate agreeing.

**Not verifiable from the agent environment**: captured output makes `Interactive` always false
there, so the drawing half needs a person at a real terminal. The refusal half was exercised and
exits 2.

---

## D5 — What the list shows, and what it deliberately does not

**Decision.** Variant, size, whether this machine detected it, and whether it is installed and
verified.

**Rationale.** Each earns its place from a failure. **Size** because the choice spans 17 MB to
308 MB and LM Studio #2089 asks for exactly this inventory. **Detected** because it is this
machine's own answer and the reader is choosing against it. **Installed** because that download
costs nothing. **Verified** because ADR 0012 exists and a check nobody can see stops happening
silently (Foundry Local [#906](https://github.com/microsoft/Foundry-Local/issues/906)).

Left out on purpose: a predicted speed, which ADR 0016 deferred and which would borrow the
credibility of the exact sizes beside it; the digest, which is not actionable while choosing; and
the driver version a variant needs, which is the table D1 refuses to keep.

**The mark reads "detected", not "recommended".** Detection is a file-presence test and this
repository has measured it being wrong — a Quadro P620 reported CUDA and the CUDA payload then
enumerated nothing.

**The CPU archive is not marked as detected.** It is always a candidate, being the terminal
fallback, so a tick there would be one no probe put there and a reader could no longer tell which
ticks are hardware findings. It reads "always works". Found by running the command and looking at
the column, not by a test.

---

## Consequences

- A machine whose driver cannot run the newest CUDA archive now recovers to the older CUDA build
  instead of falling to Vulkan or the CPU, with no new configuration and no version table.
- `--variant` reaches the OpenVINO, SYCL and OpenCL archives, which were published all along and
  unreachable because their accelerators are not in the detection enum. Detection is unchanged; what
  changed is that it is no longer the only way in.
- `rin backend ls` now names a pinned variant. It did not at first, and `backend ls` reported the
  default selection while `config.json` held a variant — the "advertised behaviour disagrees with
  the code" defect this repository has a rule about, found by running the command.
- `use` performing a download makes it slow and able to fail. That is the point of it.
