# ADR 0002 — Model knowledge is fetched, not baked

- **Status:** Accepted
- **Date:** 2026-07-25
- **Context:** The engine has to answer three questions — what does this name refer to, what can this
  machine run, and where do the bytes come from. All three depend on facts that change weekly, while
  the binary that answers them ships monthly at best.

---

## D0 — The binary contains algorithms, not facts

**Decision.** Classify every piece of knowledge by how fast it changes, and let the rate of change
decide where it lives.

| Kind | Examples | Changes | Lives |
|---|---|---|---|
| Algorithm | KV-cache sizing, quantization bit-widths, GGUF parsing, offload planning | Years | Compiled in |
| Slow fact | Quantization token vocabulary, architecture memory coefficients | Months | Compiled in, overridable by the index |
| Fast fact | Which models exist, which quants, what size, current llama.cpp build | **Days** | **Fetched at runtime** |

**Rationale.** "An RTX 4070 with 7.2 GB free needs N bytes for a Q4_K_M 27B at 8K context" is an
algorithm and will be true for years. "The model worth running today is Qwen3" is a fact that was
already two major versions stale when it was written: at the time of this ADR, Hugging Face served
`unsloth/Qwen3.6-27B-GGUF` at 772,850 downloads while Qwen3 was long superseded.

A curated catalogue compiled into the binary decays exactly the way a language binding decays
against a fast-moving native library — the failure mode that ADR 0001 D4 rejects LLamaSharp for.
Repeating it one layer up would be inconsistent.

**Trade-offs.** A network dependency for the best experience, and an index pipeline to operate. Both
are mitigated by D3.

---

## D1 — Recommendations are filtered structurally, never editorially

**Decision.** A model enters the recommendation pool only if it satisfies **structural** tests over
registry metadata. Maintain no hand-curated list of good models.

The tests:

1. **The repository publishes GGUF artifacts.**
2. **It declares a base model, and the relation is a quantization** — not a fine-tune, adapter or
   merge. Hugging Face encodes this as a `base_model:quantized:<X>` tag; ModelScope exposes a
   `BaseModel` field.
3. **That base model is terminal** — the base has no base of its own, so it is an original model
   rather than somebody's derivative.
4. **The repository name is a minimal extension of the base name.** The difference may consist only
   of quantization vocabulary (`GGUF`, `imatrix`, `i1`, `IQ*`, `Q*_K_*`), which is a small and
   stable set.

**Rationale.** Ranking by popularity fails outright. Measured on Hugging Face for `Qwen3.6`, the
second most downloaded GGUF repository was `HauhauCS/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive`
at 2,057,103 downloads — ahead of the genuine `unsloth/Qwen3.6-27B-GGUF`. Popularity measures
attention, not fidelity.

Test 3 is the decisive one. Grouping every `Qwen3.6-27B` GGUF repository by its declared relation
gives:

```
17  base_model:quantized:Qwen/Qwen3.6-27B                            → terminal, admitted
 5  base_model:quantized:bottlecapai/ThinkingCap-Qwen3.6-27B         → base is itself derived
 2  base_model:finetune:Qwen/Qwen3.6-27B                             → not a quantization
 2  base_model:quantized:llmfan46/Qwen3.6-27B-uncensored-heretic-v2  → base is itself derived
 1  base_model:quantized:DavidAU/Qwen3.6-27B-Fable-Fusion-711-...    → base is itself derived
```

One rule separates seventeen faithful quantizations from every derivative, and it required no
knowledge of any of those publishers. Critically, the rule does not age: when Qwen 3.7 appears, a
repository declaring `base_model:quantized:Qwen/Qwen3.7-27B` is admitted automatically.

Test 4 exists because test 3 has one gap. `HauhauCS/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive`
declares a terminal base and would pass, despite having modified behaviour. Subtracting the base
name leaves `Uncensored-HauhauCS-Aggressive`, which is not quantization vocabulary, so test 4
rejects it.

**Publisher preference is a tie-breaker, not a safety mechanism.** Once the structural tests have
admitted seventeen candidates for the same model, choosing between `unsloth` and
`lmstudio-community` picks a different quantization of the *same* weights. A wrong choice yields
noise, not a wrong model — which is what makes it cheap to maintain.

**Trade-offs.** A genuine model whose publisher omits `base_model` metadata is excluded until an
entry is added to the exception table. That table is a reviewable file in this repository, and it
handles edge cases rather than being the primary mechanism, so it does not grow with the ecosystem.

**Rejected.** A curated allow-list of models (grows without bound, encodes personal taste, decays),
and ranking by downloads (demonstrably surfaces modified derivatives first).

---

## D2 — We report facts and fit, not quality

**Decision.** Present provenance and measured feasibility. Do not rank models by how good they are.

Output is of the form *"these are faithful quantizations of an upstream original model, and here is
what each costs on your hardware"* — base model, quantizer, licence, size, and the predicted
placement and speed on the devices actually present. Ordering is by fit, never by merit.

**Rationale.** Judging model quality is an editorial position that would need constant revision and
that we have no privileged basis for. Feasibility on the user's own hardware is something only we
can compute, and it is exactly what the scheduler already needs.

---

## D3 — A refreshable index, with the direct path always available

**Decision.** A scheduled CI job crawls the registries and publishes an index artifact. Clients
fetch it conditionally with ETag, cache it with a TTL, and fall back to a snapshot embedded at build
time. The index also carries the recommended llama.cpp build number.

**Rationale.** Fetching per query would couple every client to registry API shapes and rate limits;
a published index moves that coupling into one CI job. Carrying the backend build number in the same
artifact means a user gets a newer llama.cpp without waiting for a release of this project — the
capability ADR 0001 D3 pins as data, now refreshable at runtime.

The direct path must never depend on the index: `rin run hf:Qwen/Qwen3.6-27B:Q4_K_M` resolves
against the registry directly. **The index optimises discovery; it is never a prerequisite for
running a model.** This keeps the index from becoming a single point of failure.

**Staleness is always disclosed.** A cached index past its TTL is used, and its age is stated. Stale
recommendations must never be presented as current.

> **Update (2026-07-29).** The sentence "The index also carries the recommended llama.cpp build
> number" is **withdrawn**. Measured while building backend selection: `ModelIndex` has no such
> field and never had one, so this was a claim nothing implemented.
>
> It is withdrawn rather than built. The index is a **discovery** layer, not a resolution one, and a
> build number decides which binary *executes* — so the rule this repository already applies to
> model names, that a name you do not control must not decide what gets run, applies with more force
> here, not less. It would also be a fifth precedence tier answering a question four tiers already
> answer. Backend builds are selected from what is installed and from two settings the user owns;
> see [ADR 0025](0025-backend-build-selection.md).

> **Update.** The separation this section describes has been made structural rather than
> conventional: **a short name is no longer executable at all.** `ModelResolver` takes no index, so
> nothing on the path that runs a model can consult one; `rin run`, `rin pull` and `rin fit` refuse a
> short name and print the qualified references it names today, each as a command that can be run as
> written. `rin search` and `rin doctor` print the same runnable form rather than the alias alone.
>
> The reason is that the previous arrangement made this ADR's own promise conditional. "The index
> optimises discovery; it is never a prerequisite for running a model" was true of a *qualified*
> reference and false of a short name, and a short name was the form the documentation put in front
> of new users first. The index was therefore a prerequisite for the advertised path.
>
> **A short name is a promise this project has no standing to make.** We do not host models. An alias
> is one crawl's conclusion about third-party repositories, and it moves with download rankings and
> with the crawl's own parameters. Measured while making this change, at `--top 12`
> `qwen3.6-27b` resolved to `unsloth/Qwen3.6-27B-MTP-GGUF` — a different artifact from the plain
> repository, reached by changing nothing but the crawl depth. Pinning HF commits and blob digests
> below (ADR 0001 D7) while the top-level name drifts is a guarantee that stops where it is most
> visible.
>
> **RamaLama is the same position and the same answer.** It is by the Podman authors, hosts no models
> and pulls from Hugging Face and ModelScope; `transports/transport_factory.py` ends in a hard error
> for a name that is neither an alias nor prefixed with a transport. Its `shortnames.conf` is also
> the evidence for going further: the file's own header calls the TheBloke repositories "legacy and
> may be outdated" while `codellama` and `llama2` still point at them. That is D1's decay, in the
> nearest comparable project, in the file that is supposed to prevent it.
>
> **The alternatives are printed and nothing is prompted for.** This is winget's shape — `Multiple
> packages found matching input criteria. Please refine the input.`, the matching rows, and a
> non-zero exit, pinned by winget's own end-to-end test asserting
> `ERROR_MULTIPLE_APPLICATIONS_FOUND`. Podman is the counter-example: its `enforcing` mode prompts
> through `promptui.Select`, and the prompt is what broke — `containers/podman` #16629 in tmux and
> the VS Code terminal where `IsTerminal()` reports false, #11489 in a non-interactive VM shell, and
> #12320 for Docker-compatible API clients. One resolution serves an interactive `rin run`, a
> scriptable `rin pull` and the SDK, which can never prompt; deciding by whether standard output is a
> terminal would mean a command that works in a shell and fails in CI.
>
> **What discovery keeps.** `rin search` and `rin doctor` still answer "which model", which is the
> question a newcomer actually has and the one ollama has never answered — a `search` command has
> been open there since #2387 and #10046. Only the last step changes: the answer is a reference the
> user pastes, which persists in their history and their scripts, rather than a selection that
> evaporates. The index failing now degrades discovery instead of blocking a run.
>
> **Rejected with it:** pinning a resolved alias locally on first use, which needs a rule for what
> happens when the index later disagrees — a rule that would exist only to disambiguate the
> optimisation that created it.

---

## D4 — Two registries: Hugging Face and ModelScope

**Decision.** Support Hugging Face and ModelScope as peer sources behind an `IModelSource`
abstraction that yields a source-neutral artifact description. Selection defaults to measuring
reachability and latency, and can be pinned explicitly.

**Rationale.** Hugging Face is impractical for users in China, where ModelScope is the effective
registry. Verified during this ADR, ModelScope is not a degraded alternative:

- It serves 20,122 GGUF repositories, including the same mainstream quantizers
  (`unsloth`, `lmstudio-community`, `ggml-org`).
- It exposes a `BaseModel` field, so **the D1 filter applies unchanged**. Checked model by model
  against Hugging Face, the two registries produce identical verdicts, including rejecting
  `bottlecapai/ThinkingCap-Qwen3.6-27B-GGUF` for a non-terminal base.
- Its file listing carries `Sha256` and an immutable `Revision`, which is precisely what ADR 0001 D7
  requires for verification and provenance.

Support is therefore a source adapter, not a redesign.

**This also settles where model acquisition belongs.** `llama-server` can download from Hugging Face
but has no ModelScope support — searching llama.cpp's argument handling and documentation finds no
reference to it. Delegating downloads to the worker would leave those users unserved, so acquisition
stays a first-party responsibility and the worker only ever receives a local path. That is the
division ADR 0001 D7 already implies.

Content addressing makes multi-source free: the same GGUF has the same digest from either registry,
so switching sources cannot duplicate stored bytes.

**Region detection measures, it does not geolocate.** Automatic selection probes both registries and
prefers the reachable, faster one, falling back on failure. Inferring a user's location from their
address would be both unreliable and presumptuous.

**Trade-offs.** ModelScope's API carries no public stability guarantee — search is `PUT /api/v1/models`
while `POST` returns 401, which is not documented. The adapter is therefore kept thin and
replaceable, and because D3 puts the crawl in CI, an API change breaks one scheduled job rather than
every installed client.

---

## D5 — The short command is `rin`

**Decision.** The product, repository and NuGet packages are named `Rodel.Inference`; the executable
and the command a user types is **`rin`**.

**Rationale.** `Rodel` is a brand prefix shared with other products, so the product keeps the long
name — but a CLI is typed dozens of times a session and must be short. This is the `ripgrep`/`rg`
arrangement: one binary, brand name in the package and the help header, short name on the command
line.

The natural abbreviation `ri` is unusable. PowerShell defines `ri` as a **ReadOnly alias for
`Remove-Item`**, and alias resolution precedes external command lookup, so `ri run <model>` would
never reach this executable — and `ri <path>` would delete that path. `rin`, `rinf`, `rif` and `rli`
were all checked against the default PowerShell session and are unclaimed; `rin` is the shortest
that keeps the mnemonic.
