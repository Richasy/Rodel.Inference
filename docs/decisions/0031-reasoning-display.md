# ADR 0031 — A model thinks out loud, and the wait says what it is waiting for

*Status: accepted.*

## Context

`rin run` printed a static `(thinking) ` while a model reasoned, then overwrote it with the answer.
The reasoning itself was thrown away one layer before the screen:

```csharp
case InferenceEvent.ReasoningDelta:   // no variable at all
    writer.Reasoning();
```

The text was never missing. Measured against a real daemon, it is on the wire in both shapes —
`message.reasoning_content` when not streaming, `delta.reasoning_content` in every streamed frame —
and `LlamaServerStreamReader` turns it into a first-class `InferenceEvent.ReasoningDelta` that the
Anthropic, Responses and Chat Completions surfaces all render. Only the CLI dropped it.

Two smaller defects came with it. The indicator was erased with a bare carriage return, which moves
the cursor without clearing, so anything shorter than its eleven columns left residue — measured by
driving `AnswerWriter` through reflection, a three-character answer displayed as `391inking) `. And
nothing moved between sending a turn and the first token, which on a cold worker with a long prompt
is several seconds of a command that looks hung.

## Decisions

**D1. The reasoning is shown, because it exists and was being discarded.** A case that binds no
variable compiles, reads as deliberate, and is invisible to every test of the layers around it. The
payload is bound and written.

**D2. A spinner covers the wait, and stops the moment anything can be drawn.** It is a *waiting*
affordance, not a generating one — the same rule as ollama's classic CLI, where the first delta of
any kind calls `p.StopAndClear()`. It ticks at 100 ms, matching upstream.

**D3. The spinner's label comes from the model, not from the stream.** `ModelCapabilities.Reasoning`
is read from the GGUF header and is known before the request is sent, which is exactly and only the
window the spinner is alive for: a label chosen when a `ReasoningDelta` arrived could be applied
only after there was nothing left to label. A model that declares reasoning is waited on with
`thinking`; anything else, including a model whose header could not be read, says `generating`.

**D4. The spinner keeps running while reasoning is hidden.** That is precisely the phase during
which nothing else reaches the screen, so stopping on the first reasoning delta would freeze the
display for as long as the model thinks. ollama's condition is literally the same one.

**D5. One setting with three values, not two boolean flags.** `--thinking auto|always|never`. A
`--hide-thinking` beside a `--show-thinking` would be two knobs on one axis that can be passed
together, and the rule resolving that contradiction would exist only because both were offered —
the shape this repository already paid a precedence tier for. Only `auto` reads the destination.

**D6. `auto` shows it on a terminal and never in a redirected stream.** The two destinations want
opposite things: watching a model work is useful, and `rin run model "p" > answer.md` is asking for
something committable, which reasoning is not part of. `always` is the escape hatch for archiving
it, and it forces the content without ever forcing the animation that accompanied it.

**D7. The spinner is given nowhere to draw rather than a rule about when to keep quiet.** It gets a
null writer when not rendering. ollama [#4686](https://github.com/ollama/ollama/issues/4686) is the
other arrangement: frames and `failed to get console mode for stdout` written into a user's file.

**D8. Erase to end of line where the terminal understands it.** The space fallback is correct but
blanks exactly the columns it drew, so a shorter line written afterwards leaves the difference as
trailing whitespace — invisible on screen and still present in a copied line. `ESC[K` where ANSI is
available, spaces where it is not, and never a bare carriage return, which is the defect being
replaced.

**D9. The spinner locks against the writer and stops idempotently.** A ticker thread and the stream
consumer share one line, and `Stop()` is reached from `Text`, `Tool`, `Complete` and `Dispose` — so
several times in every turn. ollama has four open reports of getting this wrong:
[#17181](https://github.com/ollama/ollama/issues/17181) and
[#17445](https://github.com/ollama/ollama/issues/17445) are data races on the ticker and the frame
index; [#16409](https://github.com/ollama/ollama/issues/16409) and
[#16201](https://github.com/ollama/ollama/issues/16201) are nil dereferences of a spinner already
stopped. The timer is disposed *outside* the lock its callback takes, so a callback in flight wakes,
sees the flag, and writes nothing.

**D10. Reasoning is written as plain text, never rendered as Markdown.** It routinely ends inside an
unclosed fence, and rendering it would give it the same visual weight as the answer it is
subordinate to. It is escaped, because a model reasons in prose full of brackets and Spectre reads
those as markup.

**D11. The two channels are never merged.** Reasoning folded into the answer field is ollama
[#9137](https://github.com/ollama/ollama/issues/9137), where the content becomes unpredictable and
every downstream tool has to guess where the answer begins. The separation this project already
maintains from the worker out to every protocol is maintained on screen too, by a blank line and a
heading rather than by interleaving.

**D12. Both placements get the same treatment.** `rin run` may hold its conversation in a service's
worker, and that is the same conversation to the person having it. The settings are threaded into
`AttachedRun.Exchange` rather than defaulted there, and no argument carrying a display decision has
a default at all: every call site passes both, so a default could only ever hide one that forgot —
the `--mmproj` failure this repository already recorded, where a defaulted parameter meant a
projector was never passed to a worker while everything around it looked complete.

## Consequences

`rin run` on a reasoning model now shows the model working and then its answer:

```
> rin run hf:ggml-org/Qwen3-0.6B-GGUF:Q4_0 --ctx 4096 -p "What is 6*7? Be brief."

thinking
Okay, so the user is asking, "What is 6*7?" and wants it to be brief. Let me think. First,
multiplication is a basic math operation. 6 times 7... Well, 6 multiplied by 7 is straightforward.
Let me calculate that. 6*7 equals 42. So the answer should be 42. But wait, the user wants it to be
brief. So maybe just say "42" as the answer. That's concise and clear.

42
```

The redirect rules are asserted rather than described: no reasoning and no spinner byte reaches a
redirected stream under `auto`, `always` writes the reasoning and still no spinner byte, and the
erase leaves nothing visible under either terminal capability.

## Deferred

**A `/think` command inside a session.** ollama has one, and it changes the *request* rather than
the display. This ADR is only about what is shown; whether thinking can be turned off at the model
is a separate question, and `llama-server`'s `enable_thinking` is the lever it would pull.
