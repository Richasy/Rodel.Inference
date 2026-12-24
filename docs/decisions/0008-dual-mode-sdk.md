# ADR 0008 — One API, two modes, and the mode is never a secret

**Status:** Accepted
**Date:** 2026-07

## Context

A .NET application should be able to add one package and hold a local conversation. It should also,
when a service is already running on the machine, use that service rather than starting a second
engine of its own — because two applications open at the same time must not each hold their own copy
of an 8B model.

Everything underneath already exists. `ModelScheduler` decides residency and supervises worker
processes; the daemon renders an OpenAI-compatible surface from the canonical `InferenceEvent`
stream. What was missing was the layer a library consumer actually binds to, and the decision of
which of those two things is serving them.

This is a discovery-and-precedence problem, which is the one class of problem this repository has
already got wrong once (ADR 0002's storage paths, whose "home" variable ranked below the file the
CLI said it beat). It is also the class of problem upstream projects get wrong repeatedly, and their
issue trackers were read before anything here was designed.

## Decisions

### D1. The facade is a new package, because `Core` structurally cannot host it

`Rodel.Inference.Core` must never reference a concrete backend — that is what makes a second backend
possible. But Embedded mode has to construct one: a `LlamaCppRuntime` for the scheduler to drive.
The facade therefore cannot live in `Core`, and the executable is the only other project that
composes a backend, which is not something a library can reference.

So: `src/Rodel.Inference`, `PackageId` **`Rodel.Inference`** — the product name, because it is the
package the roadmap's acceptance criterion names ("adding one package").

The `Microsoft.Extensions.AI` adapters ship **in that same package** rather than in a sibling. The
argument for splitting them was dependency weight, and measurement removed it:
`Microsoft.Extensions.AI.Abstractions` 10.8.1 has **no NuGet dependencies at all on net10** —
`System.Text.Json` is in-box, and the package references it only for older targets. More decisively,
splitting would mean a consumer needs two packages to run the sample in the roadmap, which is the
acceptance criterion this milestone is measured against.

### D2. Embedded drives the scheduler directly; Client comes back through the canonical stream

Embedded mode calls `ModelScheduler` in-process. It does not start a loopback HTTP server. The cost
of serialising a request and parsing it again in the same process is the smaller objection; the real
one is that a listening socket inside a desktop application is reachable by anything else on the
machine, and it would race the real daemon for port 11922. ADR 0005 D7 already refuses to expose an
inference endpoint casually, and an in-process control plane would be exactly that.

Two code paths must then produce identical behaviour, and *discipline is not a mechanism*. So the
client path does not translate the wire format into consumer-facing types. It parses the OpenAI
stream **back into `InferenceEvent`**, and both paths share one `InferenceEvent → ChatResponseUpdate`
translator:

```
            ┌ Embedded: ModelScheduler → IInferenceWorker ┐
InferenceEngine                                            ├→ InferenceEvent → one translator → IChatClient
            └ Client:   HTTP SSE → parsed back to canonical┘
```

Consistency is then a property of the structure rather than of care taken. It is verified anyway:
`DualModeEquivalenceTests` drives one scripted canonical stream through both paths — the client path
using the daemon's **real** renderer — and asserts the resulting updates are identical, including
for parallel tool calls, reasoning, usage and failures.

This also settled the question of whether to publish the daemon's wire DTOs so both halves could
share them. They stay internal (they exist to be serialized, not compiled against), and the client
declares its own minimal set. A shared type would not have caught a difference in *meaning*, which
is the only difference that matters; the equivalence test does.

### D3. Precedence is one ordered list, and only the first candidate is tried

| Order | Source | Kind |
|---|---|---|
| 1 | `InferenceEngineOptions.Endpoint` | stated |
| 2 | `RODEL_INFERENCE_ENDPOINT` | stated |
| 3 | `daemon.json`, written by a running `rin serve` | probed |
| 4 | `http://127.0.0.1:11922` | probed |

Nothing walks further down the list after a failure. Falling through would mean an endpoint somebody
configured could be silently replaced by a guessed one.

There is deliberately **no configuration-file tier**. `StorePaths` has one for a specific reason —
a daemon runs as another account and never sees a user's exported variable (ollama
[#1560](https://github.com/ollama/ollama/issues/1560),
[#9877](https://github.com/ollama/ollama/issues/9877)) — and that reason does not transfer: the
process reading an endpoint here is the user's own application, which sees the user's own
environment. Adding the tier anyway would add a fourth thing that can disagree with the other three.

### D4. One rule for failure: stated must answer, probed need not

- A **stated** endpoint (tiers 1–2) that does not answer fails `CreateAsync`.
- A **probed** endpoint (tiers 3–4) that does not answer means the engine is hosted in-process.

`Mode` turns the looking off in either direction: `Client` fails instead of hosting, `Embedded` never
looks at all.

This is one rule, not a pile of special cases, and it is what keeps "the mode is transparent" from
meaning "the mode is unpredictable". The failure it prevents is specific: a typo in a variable
becoming an application that quietly holds a second copy of the model. ollama's `envconfig` warns and
substitutes its default port on an unparseable value; here the value as written is handed back
instead.

### D5. `/health` identifies the service, because a status code is not an answer

`GET /health` returned an empty `200`. Any process can hold a port and return that, so a probe could
not tell this daemon from anything else — and both wrong answers are expensive: attaching to a
stranger, or hosting a second engine because a live service went unrecognised. Foundry Local
[#146](https://github.com/microsoft/Foundry-Local/issues/146) is the stale half of this, a stop that
left a process holding the port; ollama's handshake is a bare `HEAD /` with nothing to identify it.

`/health` now answers `{"service":"rodel-inference","version":"…"}`. The version is reported and
never negotiated: a version check that refuses to talk is a second way for a correctly configured
machine to end up running two engines.

### D6. A running daemon records where it can be reached, and the note is not trusted on its own

A fixed default port is not enough. `rin serve --port 9999` would otherwise be invisible to every
client, and here invisibility costs a second copy of the weights. Foundry Local reaches the same wall
from the other side — a fresh port per run, breaking clients that recorded the old one
([#317](https://github.com/microsoft/Foundry-Local/issues/317)), and a `--port` that was not honoured
at all ([#13](https://github.com/microsoft/Foundry-Local/issues/13)).

`daemon.json` sits beside `config.json` and holds one field: the endpoint. It carries no process id,
no start time and no lock, because none of them would be consulted — the handshake already answers
"is it alive and is it ours" better than any of them could. That also removes the need for a rule
about cleaning up a stale file: a note left by a daemon that died fails the handshake and is ignored.

### D7. A bind address is converted to a connect address where it is written

`0.0.0.0` and `::` are valid to listen on and are not routable targets. Three independent projects
shipped this defect: ollama [#13377](https://github.com/ollama/ollama/issues/13377) — a Windows
desktop application stuck on a loading screen forever — fixed in
[#14885](https://github.com/ollama/ollama/pull/14885) by adding a dedicated `ConnectableHost()`;
ollama-python [#407](https://github.com/ollama/ollama-python/issues/407), the same bug unfixed; and
llama.cpp [#17862](https://github.com/ggml-org/llama.cpp/issues/17862), where its own router told a
child to connect to `0.0.0.0` and logged "failed to notify router server".

The conversion therefore happens when the daemon writes its note, not when a client reads it —
ambiguity resolved at write time cannot recur at read time. A client-supplied endpoint is normalized
too, because that value is written by a person and cannot be normalized any earlier.

The default endpoint is spelled `127.0.0.1`, never `localhost`. Measured on this machine: `localhost`
resolves to `::1` first, and `[::1]:11922` is refused while `127.0.0.1:11922` connects. A probe that
took the first resolved address would conclude no service was running.

### D8. No service is ever started

`CreateAsync` does not spawn a daemon. Hosting in-process is a complete answer to "nothing is
running", and an application that silently installs a persistent background process is a thing users
object to — ollama [#8783](https://github.com/ollama/ollama/issues/8783), 28 reactions, "Ollama
Auto-Starts on Windows Without User Permission". Foundry Local does auto-start, via a CLI shell-out;
LM Studio deliberately does not and tells the user to start it.

### D9. The mode is transparent but inspectable

`Mode`, `Endpoint` and `Resolution.Explanation` say which path was taken and why. This is not
standard: Foundry Local, LM Studio, OllamaSharp and LLamaSharp all expose a resolved endpoint at
most, and none report a mode — because none of them have two. The cost of not reporting it is
specific and silent, so it is always printable:

```
mode      Embedded
endpoint  (none)
why       no service answered at http://127.0.0.1:11923/ (from daemon.json), so the engine is hosted in this process.
```

### D10. Tool-call arguments are assembled for `Microsoft.Extensions.AI`, not forwarded

The canonical stream carries argument fragments because OpenAI-compatible HTTP clients require them
(ADR 0005 D3, ollama [#9092](https://github.com/ollama/ollama/issues/9092)).
`Microsoft.Extensions.AI` requires the exact opposite: a `FunctionCallContent` whose `Arguments`
dictionary is complete. Its own OpenAI adapter buffers per tool-call index and emits one consolidated
content after the stream ends, and `FunctionInvokingChatClient` will not act on anything less — the
confusion in dotnet/extensions [#5542](https://github.com/dotnet/extensions/issues/5542).

Assembly therefore happens in the translator, keyed by call id, and completes at the terminal event
rather than at `ToolCallCompleted` — because Chat Completions has nowhere to render that event, so it
does not survive the wire and the two modes would otherwise disagree.

Every update carries the same `MessageId` as `ResponseId`, since the library starts a new message
whenever the id changes and a response whose updates disagree folds into several assistant messages.
Usage is attached as `UsageContent`, because an update has no usage property. `GetResponseAsync` is
folded from the same updates the streaming path yields, so the two shapes cannot disagree.

### D11. The facade exposes no load options and no store override

Context length, GPU layers and keep-alive are not on this API. A service owns residency for the whole
machine, so those settings could only ever apply in Embedded mode — and a setting honoured in one
mode and ignored in the other is worse than not having it, because nothing tells the caller which
they got. `rin run` and `rin serve` remain where those decisions are made.

The same argument deleted a models/runtimes directory override that this design originally carried:
it has exactly the shape the paragraph above rejects, since an attached service has its own store.
An application that needs a different store sets `RODEL_INFERENCE_MODELS`, which every part of this
project already reads.

### D12. `ModelLocator` moved into `Core`; `ModelLoadException` covers serving as well as loading

Locating a stored model was `internal` to the executable while depending only on `ModelStore`. Both
modes need the same answer, so it moved to `Core/Store` rather than being copied — two copies would
be two definitions of "the model exists".

`ModelLoadException` is reused for a worker that fails mid-stream rather than adding a second
exception type. A caller cannot act differently on "never started" and "stopped part-way", both
carry the same `InferenceError`, and a second type distinguished by nothing anyone branches on is
another thing to document and catch.

## Consequences

- Client mode is one HTTP round trip slower to start (the handshake) and pays an
  OpenAI-to-canonical parse per response. Both are loopback and neither is on the token path.
- The digest of a model does not survive the wire: Chat Completions has nowhere to put it, so an
  attached engine knows the model by name only.
- Images and audio are not carried. The daemon's request reader accepts text parts, so anything else
  would be accepted and silently not reach the model — a wrong answer rather than a missing feature.
  **Update (ADR 0023, 2026-07-29):** no longer true. The daemon reads image and audio parts, and
  both facade modes carry them; a text-only message is still sent as a plain string, so the bytes of
  a text-only conversation are unchanged. Media a model cannot accept is refused before a worker is
  launched rather than dropped.
- `CachedPromptTokens` is not on the OpenAI usage shape and is lost in Client mode.
- A response that ends without `data: [DONE]` is reported as a failure, not as a normal stop. A
  service that dies mid-stream otherwise looks exactly like a model that finished, which is the worst
  shape a failure can take: a silently truncated answer with nothing to distinguish it.
- A resolved endpoint always ends in a slash. `new Uri(base, "v1/models")` resolves against the
  containing directory, so `https://gateway/inference` would otherwise become
  `https://gateway/v1/models` and quietly drop the prefix a reverse proxy serves under.
- **Update (2026-08-13):** the handshake is tri-state, not boolean. No response, a 404, or a
  successful response without the Rodel identity means “absent” and an auto-discovered candidate may
  fall back. A 401/403 or another health error proves something answered but failed, so it is
  propagated; treating it as absence silently launched a second engine whenever a discovered daemon
  required an API key.

## Gap analysis against ollama's client library

Read against `ollama/api/client.go`, `api/types.go` and `envconfig/config.go`:

- **Model lifecycle on the facade** (`Pull`, `Delete`, `Copy`, `Show`, `Push`) — **deferred**. The
  roadmap scopes this milestone to the two modes and the adapters, and pulling brings progress
  reporting, provenance display, disk checks and cancellation with it. `rin run` covers it today, and
  the error a missing model produces names the command. `GetModelsAsync` **was** added, because the
  session already computed that answer internally and not exposing it was an asymmetry: the engine
  could say whether one model was there but not what was.
- **Per-request knobs ollama carries** (`KeepAlive`, `Think`, `Truncate`, `Logprobs`) — **OK**.
  `ChatOptions` is the contract here, and inventing passthrough for options the abstraction does not
  express would be a second, undocumented API.
- **Host parsing** — deliberately stricter. ollama strips surrounding quotes and accepts a bare
  `:1234`, and it coerces an out-of-range port onto its default with a warning. Refusing and quoting
  the value back is the same decision as D4: the rejection message shows the stray quotes, which is
  more diagnostic than silently removing them.
- **Auto-start on connection refused** (`cmd/cmd.go`) — **OK**, and deliberately not done; see D8.
- **Unreachable-service message** — ours names the endpoint, the source that chose it, and the
  command to fix it. ollama's is "could not connect to a running Ollama instance".

## Deferred

**`rin run` still starts its own worker and does not attach to a running daemon**, so the same model
can be loaded twice by a CLI session and a service. That is the same class of waste this ADR removes
for library consumers, but converging it is a separate decision with its own trade-off: `rin run`
prints the hardware probe, the fit plan and the measured allocation, and an attached session cannot
produce any of those. The endpoint resolution and handshake built here live in `Core` and are ready
for it.
