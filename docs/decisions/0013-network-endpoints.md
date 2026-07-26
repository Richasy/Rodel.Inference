# ADR 0013 — A mirror is configured; a proxy is not

- **Status:** Accepted
- **Date:** 2026-07-27
- **Related:** ADR 0002 (HF + ModelScope dual sources), ADR 0009 (a service runs as another account)

## Context

This project makes outbound HTTPS to Hugging Face, ModelScope, `api.github.com` and the GitHub
release CDN. A substantial part of its audience is in mainland China, where the public Hugging Face
hub is frequently unreachable — so "restricted network" here is not an enterprise-policy edge case
but the ordinary condition.

Two different problems get conflated. A **proxy** relays a connection to a host; a **mirror**
replaces the host. They need different answers, and only one of them needs code.

## Measured first

On this machine, with `HttpClient.DefaultProxy`:

| Condition | `DefaultProxy` | Result for `huggingface.co` | Result for `127.0.0.1` |
|---|---|---|---|
| no variables | `HttpWindowsProxy` | follows Windows settings (incl. PAC) | bypassed |
| `HTTPS_PROXY` set | `HttpEnvironmentProxy` | that proxy | bypassed |
| `https_proxy` set (lowercase only) | `HttpEnvironmentProxy` | that proxy | bypassed |
| `NO_PROXY` set | — | honoured | bypassed |

And every `HttpClient` in this project is constructed plainly — there is no `UseProxy = false` and
no custom handler anywhere in `src/`.

## Decisions

### D1. No proxy configuration of our own

The framework already honours the Windows system proxy, `HTTPS_PROXY`/`https_proxy` in both
casings, `NO_PROXY`, and bypasses loopback. Adding a setting would duplicate it and give one
question two answers — and a user who set the standard variable would have to discover that ours
was overriding it.

That the loopback bypass is automatic matters more than it looks: the daemon talks to its workers
over `127.0.0.1`, and a corporate proxy interposed there would break inference itself while looking
like a network problem.

### D2. What was missing is diagnosis, so `rin doctor` reports the proxy

Before this, a download failing behind a corporate proxy produced nothing on screen that said
whether a proxy was even involved. `ProxyProbe.Describe` asks `DefaultProxy` what it would do for a
given target and reports it — it configures nothing, which is the entire point.

### D3. A mirror **is** configured, and the variable is `HF_ENDPOINT`

Not a name this project invented: it is what `huggingface_hub` reads. Anyone who has followed mirror
instructions before already has it set, and it already works here. Inventing
`RODEL_INFERENCE_HUGGINGFACE_ENDPOINT` would have been a second name for a thing that has a standard
one, and the user would have had to discover it.

The plumbing already existed — `HuggingFaceSource` took an endpoint and `CommandContext` never
passed one — so the mirror was one wiring change and a resolver away. Both the metadata calls and
`GetDownloadUri` compose against it, so a mirror redirects the whole transfer rather than only
search.

### D4. Resolution is the ordered list, and the file is a tier

`HF_ENDPOINT`, then `config.json`, then the public hub — the same shape `StorePaths` uses, for the
reason recorded there: a nested fallback silently ranks a setting below every earlier tier, and that
is the only precedence defect this repository has had. Every ordered pair is tested, not just
adjacent ones.

The configuration file earns its tier for the same reason it does for paths: a Windows service runs
as `LocalService` and never sees a variable exported into somebody's shell (ADR 0009). Without it, a
user who installed the service could set `HF_ENDPOINT` forever with no effect.

There is no command-line tier. A registry endpoint is a property of where you are, not of one
invocation, and `--models-dir` exists because a single command can legitimately want a different
store.

### D5. The origin travels with the value

`rin config` and `rin doctor` both print `https://hf-mirror.com/ (HF_ENDPOINT)`. Nobody being able
to tell which setting won is the most reported configuration failure in this class of tool — ollama
[#14347](https://github.com/ollama/ollama/issues/14347) is somebody who configured everything
correctly and had no way to see why it had no effect.

`doctor` also measures latency **against the endpoint in effect**, so a mirror that is slow, or one
that is not there, shows up as a number rather than as a download that fails later.

### D6. An unusable value is refused at write time, and skipped at read time

`rin config set --hf-endpoint ftp://nope` is rejected before anything is saved, rather than being
coerced onto the default — ollama's `envconfig` warns and substitutes, which turns a typo into a
client talking confidently to the wrong place. At *read* time an unparseable value falls through to
the next tier instead of taking the tool down: refusing to start over a stray character would be
worse than reporting which endpoint is actually in effect.

### D7. No mirror setting for ModelScope

It is the registry people reach *for* when the hub is blocked. A mirror of it would be a knob
nobody would turn, and every knob has to be documented, tested and explained forever.

### D8. No option to skip certificate validation

A TLS-inspecting proxy's CA lives in the Windows certificate store on a managed machine, and .NET
trusts it there with no code. Beyond that, downloads are verified by digest at both layers (ADR
0012 for backends, the model store for models), so the transport is not the only thing between a
user and a bad file — and an "insecure" switch tends to become permanent.

## Consequences

- One new setting, one new variable name that users already know, and no proxy code.
- `StoreConfiguration` gains `huggingFaceEndpoint`; existing files stay valid.
- `Rodel.Inference.Core.ResolvedRegistry` is named to avoid colliding with the facade package's
  `Rodel.Inference.ResolvedEndpoint`, which a file seeing both namespaces would otherwise resolve
  ambiguously.
