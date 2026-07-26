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
| `HTTPS_PROXY` set | `HttpEnvironmentProxy` | that proxy | **proxied** |
| `https_proxy` set (lowercase only) | `HttpEnvironmentProxy` | that proxy | **proxied** |
| `HTTP_PROXY` or `ALL_PROXY` set | `HttpEnvironmentProxy` | that proxy | **proxied** |
| `NO_PROXY` set | — | honoured | honoured, if listed |

The last column was originally recorded as "bypassed" in every row. **That was wrong**, and the
correction is [D9](#d9-correction--loopback-is-never-proxied-and-that-is-our-doing).

And every `HttpClient` in this project was constructed plainly — no `UseProxy = false` and no custom
handler anywhere in `src/`. D5 changed that for local clients only.

## Decisions

### D1. No proxy configuration of our own, for traffic that leaves this machine

The framework already honours the Windows system proxy, `HTTPS_PROXY`/`https_proxy` in both casings
and `NO_PROXY`. Adding a setting would duplicate it and give one question two answers — and a user
who set the standard variable would have to discover that ours was overriding it.

This holds for registries and release CDNs. It does **not** hold for loopback; see D9.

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

### D9. Correction — loopback is never proxied, and that is our doing

**Added after this ADR shipped, because the measurement above was wrong.**

The original probe set `https_proxy` and then asked about an `http://127.0.0.1` URL. It reported
`bypassed=True`, which read as "the framework exempts loopback". It does not. That result came
entirely from the scheme not matching: an `https` proxy does not apply to an `http` URL. Measured
again with a matching scheme, against a real daemon on `127.0.0.1:11925` and a proxy pointed at a
dead port:

```
HTTP_PROXY = ALL_PROXY = http://127.0.0.1:9
DefaultProxy = HttpEnvironmentProxy
  bypassed = False
  proxy    = http://127.0.0.1:9/

plain HttpClient          -> FAILED: target machine actively refused the connection
HttpClient UseProxy=false -> 200 OK
```

The plain client did not reach the daemon sitting on the same machine. It went to the proxy.

`HttpEnvironmentProxy.IsMatchInBypassList` consults `NO_PROXY` and nothing else. There is no
implicit loopback exemption. So on any machine with `HTTP_PROXY` or `ALL_PROXY` set — normal in the
corporate networks and behind the GFW-workaround setups that are much of this project's audience —
every one of these would have been sent to a proxy:

- daemon → `llama-server` worker on `127.0.0.1:{port}`
- `rin ps`, `rin run --attach`, `rin pull` progress → daemon
- the tray → daemon
- the NuGet package's client mode → daemon

None of that is inference degrading. It stops, with an error that looks like a network fault
somewhere else entirely.

`Rodel.Inference.Core.LoopbackHttp` is the answer: local clients are built with `UseProxy = false`.
`For(endpoint)` decides from the address, so a stated **remote** endpoint keeps the proxy — turning
it off everywhere would be the simpler rule and would break the one case a proxy exists for. The
machine's own hostname is deliberately treated as remote: it resolves through DNS and on a managed
network may legitimately be proxied.

ollama reaches the same conclusion by the same route — its local client is constructed with
`Proxy: nil`.

Telling users to add `127.0.0.1` to `NO_PROXY` was considered and rejected: it is a correct
instruction that nobody can follow, because the symptom gives no reason to suspect a proxy.

`ProxyProbe.Describe` now answers loopback from `LoopbackHttp.IsLocal` before consulting
`DefaultProxy`, so `rin doctor` reports what this build will actually do rather than what the
framework would have done.

Two clients deliberately keep the proxy: `EmbeddedSession` (fetches backend payloads from GitHub)
and `CommandContext`'s registry client. Those leave the machine, which is what a proxy is for.

**The general lesson, recorded in pitfalls:** when probing proxy behaviour, the variable's scheme
must match the URL's scheme, or the answer is about the mismatch and not about the thing being
measured.

## Consequences

- One new setting, one new variable name that users already know, and no proxy code.
- `StoreConfiguration` gains `huggingFaceEndpoint`; existing files stay valid.
- `Rodel.Inference.Core.ResolvedRegistry` is named to avoid colliding with the facade package's
  `Rodel.Inference.ResolvedEndpoint`, which a file seeing both namespaces would otherwise resolve
  ambiguously.
