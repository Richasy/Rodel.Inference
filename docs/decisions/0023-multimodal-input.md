# ADR 0023 — Media is delivered, or the request is refused

**Status.** Accepted.
**Date.** 2026-07-29.
**Scope.** Image and audio input on the llama.cpp path: what makes a model able to accept it, how it
reaches the worker, and what happens to the forms this server will not touch.

---

## Context

Four fifths of the vision path was already built, and the fifth that was missing was the one that
mattered. Measured on this repository at `f0420ca`, with
`hf:ggml-org/SmolVLM-256M-Instruct-GGUF:Q8_0` pulled through its own commands:

- `ModelArtifact.IsProjector` recognised `mmproj-*`, `ModelResolver` fetched it, and the manifest
  recorded it — **99 MB, downloaded and verified**.
- `LlamaServerArguments.Build` accepted a `projectorPath`, and **nothing ever passed one**. The live
  worker's command line was `llama-server.exe --model … --host … --port … --api-key … --jinja
  --log-verbosity 4`, with no `--mmproj`. `RunCommand` destructured `projectorPath` out of its
  acquisition result and never used the variable.
- `GgufModelInspector` set `ModelCapabilities.Vision` from `vision.block_count` **on the weights**.
  Dumping both headers shows the weights carry no vision key at all, while the projector carries
  `clip.has_vision_encoder`, `clip.vision.block_count` and `clip.projector_type`. The flag could not
  be raised for any real model; `rin fit` reported a vision model as
  `chat, completion, structuredoutput`.
- All three protocol readers kept only the parts carrying a `text` property, and
  `LlamaServerWorker` serialized `message.Content.OfType<ContentPart.Text>()`. An image was dropped
  twice over.

The result was the worst shape a failure can take. A 96×96 PNG of a red circle on white, sent with
"What shape and colour is in this image?", returned **HTTP 200** and *"The image consists of a
rectangular shape with a gradient background."* — with `"prompt_tokens": 23`, which is the same
count as the text alone. The model answered confidently about a picture it had never received, and
nothing anywhere said so.

This is the second time this repository has shipped a contract element that nothing populated —
tools were parsed correctly and never serialized, and `CachedPromptTokens` had no source — so the
rule this ADR is really about is the one in `verification.instructions.md`: a feature is not done
when its parts exist, it is done when the bytes arrive.

---

## Decisions

### D1 — The projector says what a model can do; the weights do not

`ModelCapabilities.Vision` and `.Audio` are read from the projector GGUF's `clip.has_vision_encoder`
and `clip.has_audio_encoder`, and are false when no projector was pulled.

**Rationale.** This is llama.cpp's own rule, not an invention: `server_model_meta::update_caps`
reports `{false, false}` for an empty `mmproj` path and otherwise calls `mtmd_get_cap_from_file`,
which opens the projector and reads exactly those two keys. Measured here, the weights of a real
multimodal model declare nothing about an encoder they do not contain, so the previous rule was
unreachable code wearing a flag.

They are read as **booleans**, not tested for presence: a vision-only projector writes
`clip.has_audio_encoder` as `false` rather than omitting it, and presence alone would report it as
able to hear.

The test that covered the old rule was green throughout, because it built a synthetic model file
carrying `gemma3.vision.block_count` — a key no published model writes there. It has been replaced,
and one of its replacements pins that a vision key on the weights grants nothing. This is the same
failure as the invented Qualcomm vendor identifier already recorded in the pitfalls file: **a
fixture that invents its data tests the fixture**.

### D2 — The projector is part of what the model is, not a knob

`IInferenceRuntime.InspectModelAsync` and `StartWorkerAsync` take a `ModelArtifacts(ModelPath,
ProjectorPath)` instead of a path, and `ModelLocator` resolves both from the manifest so no call site
has to remember.

**Rationale.** Two methods needed the second file, which is the signal that it belongs to the model
rather than beside it. `ModelLoadOptions` was the tempting alternative and is wrong: that type holds
choices a caller may turn, each of which forces a relaunch, and which files a model consists of is
not a choice. Resolving it in one place is also the direct fix for the defect — the projector was
already on disk and already had a path, and it was lost at the one call site that had to pass it.

### D3 — Content becomes an array only when there is something that is not text

A message whose parts are all text serializes as a JSON string, exactly as before; one carrying
media serializes as an array, in the caller's order.

**Rationale.** `llama-server` accepts both. Emitting an array unconditionally would change the bytes
of every request this project already sends, for the benefit of the few that carry a picture, and
this repository asserts wire bytes. Order is preserved rather than grouped by kind because where an
image sits relative to the words around it is part of the question.

### D4 — A remote URL is refused, never fetched

`http(s)://` and `file://` are answered with 400 and a message naming the remedy. Only a `data:` URI
is accepted, and `--media-path` is never passed to the worker.

**Rationale.** Upstream's parser accepts four forms — a remote URL it downloads with
`common_remote_get_content`, a `file://` path, a data URI, and bare base64 — and **there is no
switch to disable the first**. Forwarding a caller's URL therefore makes this machine issue a
request whose destination the caller chose, which is server-side request forgery. It is a
well-trodden hole rather than a theoretical one: vLLM shipped it as
[GHSA-3f6c-7fw2-ppm4](https://github.com/vllm-project/vllm/security/advisories/GHSA-3f6c-7fw2-ppm4)
and fixed it with `--allowed-media-domains`, llama-cpp-python's `_load_image` still calls
`urllib.request.urlopen` on the raw string, and LMDeploy carries CVE-2026-63764. A local inference
server has no reason to reach the network on a request's behalf.

An allow-list was considered and rejected: it is a configuration surface, a second thing to explain,
and it exists only to enable a convenience the caller can perform itself by reading its own file.

### D5 — A model that cannot accept media refuses before a worker is launched

The inspection happens only when the request actually carries media, so text conversations pay
nothing.

**Rationale.** The same rule already applied to a rerank request for a model with no classification
head, and for the same reason: by the time the worker answers, several seconds and a device
allocation have been spent on something that was never going to work. Upstream's own answer is
additionally the wrong kind of error — it reports "image input is not supported" as HTTP **500**
`server_error`, telling a client that its own request was the server's fault. Worse, the identical
500 is what a *mismatched* projector produces, because `mtmd_init_from_file` returns null in both
cases and the real reason ("mismatch between text model and mmproj") only appears in the worker's
log.

The refusal distinguishes the two cases it can distinguish: a model with no projector at all is told
to pull one, and a model whose projector carries the wrong encoder is told that.

### D6 — The projector is charged to the memory plan

`ModelInfo.FileSizeBytes` includes the projector's bytes.

**Rationale.** Enabling `--mmproj` puts a file on the device that the estimator had never been told
about, so fixing the delivery without this would have replaced a silent drop with a silent
under-prediction. Measured: SmolVLM-256M goes from 167 MB to 266 MB, which `rin fit` now prints.

### D7 — The request body limit is raised deliberately, to 256 MB

**Rationale.** Kestrel defaults to 30,000,000 bytes. Base64 costs a third on top of the file and a
multi-turn conversation replays every earlier image on every request, so the default is reached far
sooner than its size suggests, and the failure is a bare 413 that names nothing. 256 MB sits above
the documented per-image limits of both vendors with room for a conversation of them.

### D8 — Audio ships with images, and the documentation says it was not measured

`ContentPart.Audio` and `ModelCapabilities.Audio` existed with no source, exactly like the vision
flag. The worker path, the capability read and the Chat Completions shape are identical work, so
leaving audio out would have left a second unreachable flag behind while fixing the first.

It is asserted as data and **was not run against a real audio model**, because this machine has
none. The guide says so rather than implying parity. Audio is Chat Completions only, because the
Responses and Anthropic surfaces have no audio block to read.

---

## What is deliberately not done

**`detail` is read and ignored.** llama.cpp has no equivalent, and honouring it would mean
re-encoding the image here. An unrecognised value is never a reason to refuse: OpenAI has already
extended the field once, adding `original` after `auto`, `low` and `high`.

**`file_id` images.** Both vendors offer them and both require a file store this project does not
have. Refused by name so the message is actionable.

**Anthropic's `document` block.** It carries PDFs and plain text, not images, and it is a different
feature.

**Image tokens are not reported separately.** `llama-server` folds them into `prompt_tokens` and
publishes no separate count, so a `prompt_tokens_details` field for them would be a wire field
nothing could populate — the defect this ADR opens by describing.

---

## Consequences

The same request that produced *"a rectangular shape with a gradient background"* at 23 prompt
tokens now produces **"Red"** at 91. The 68-token difference is the image, and it is the assertion
that does not depend on a 256M model's judgement.

Verified against a live daemon: the worker's command line now carries `--mmproj` pointing at the
projector blob; `rin fit` reports `vision`; an image sent to a text-only model is refused with 400
before a worker starts; and remote URLs, `file://`, an unsupported media type and malformed base64
are each refused with a message naming what was wrong.

Tests go from 901 to 938.

Three defects were found in the same area and fixed here: `rin pull` reported "1 file(s)" after
fetching two, the client package and the `Microsoft.Extensions.AI` adapter dropped media on their
own paths, and the test pinning the capability rule had invented the metadata it asserted against.
