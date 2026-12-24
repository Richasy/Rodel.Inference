# ADR 0012 — A backend payload is verified against the index, not against itself

- **Status:** Accepted
- **Date:** 2026-07-27
- **Related:** ADR 0001 (llama.cpp is consumed as a released binary), ADR 0009 (the service runs as `LocalService`)

## Context

This project does not build llama.cpp. It downloads an official prebuilt archive per release,
extracts it, and then **executes** `llama-server.exe` out of it — as a daemon that may be running as
a Windows service. Until now nothing checked what was downloaded. A dropped connection, a proxy that
rewrites content, or anything else between the CDN and the disk produced an archive that was
extracted and run without comment.

This is the only place in the project where the failure is a *security* failure rather than an
inconvenience. The model store has verified blobs by digest since it existed; the thing that gets
executed did not.

## What upstream actually publishes — measured

| Question | Answer |
|---|---|
| A `SHA256SUMS` / checksum asset? | **No.** Release `b10107` has 25 assets; none matches `sha`/`sum`/`checksum`/`sig`/`asc`/`intoto`/`sbom` |
| Signatures (Sigstore, GPG)? | **No.** There is no signing step in upstream CI |
| Authenticode on the Windows binaries? | **No.** `Get-AuthenticodeSignature` on the installed `llama-server.exe` reports `NotSigned` |
| GitHub per-asset `digest` in the release API? | **Yes, populated.** `sha256:…` on every asset checked, including a release four months old (`b8589`) |

And verified end to end rather than assumed: the smallest asset of `b10107` was downloaded and
hashed, and its SHA-256 equalled the API's `digest` exactly, with `asset.size` equalling the byte
count exactly.

## Decisions

### D1. Verify against the digest the release **API** published, and refuse without one

The archive comes from the release CDN; the digest comes from `api.github.com`. Those are different
hosts over separate TLS connections, which is what makes the digest evidence rather than decoration.

This is the distinction package managers are built on, and it is why the missing `SHA256SUMS` asset
is not the loss it first appears: a checksum file uploaded to the same release is **same-channel**,
so whoever could replace the archive could replace the sums beside it. NuGet, pip and npm all verify
a hash the *index* stated. GitHub's server-computed per-asset digest is that index hash.

A release that publishes no digest is refused rather than installed unverified. That is not a new
rule — `ModelDownloader.FetchModelAsync` already refuses a blob a registry will not describe, with
the reasoning "an unverified multi-gigabyte blob is worse than a clear failure". A backend payload
is the stronger case: it is executed rather than read.

**Rejected: pinning digests in our own binary.** Microsoft's Foundry Local does exactly this for its
native execution-provider payloads, and it is defensible for a product that ships a curated set. It
is wrong here because llama.cpp releases *daily* and this project deliberately treats the build
number as data rather than a vendored dependency (ADR 0001 D3). Pinning would mean shipping a
release of our own to consume a release of theirs.

**Rejected: trust-on-first-use with periodic re-hashing.** Re-hashing a CUDA payload is 137 MB of
reading, and doing it per launch to defend against an attacker who already has write access to the
payload directory is a poor trade.

### D2. Hash while writing, never in a second pass

`IncrementalHash` over the same buffer that is written to disk. A separate read-back of a
several-hundred-megabyte archive after the transfer would report one hundred per cent and then
appear to hang — which is the shape of ollama
[#1736](https://github.com/ollama/ollama/issues/1736), 83 reactions on a download that "slows to a
crawl at 99%".

### D3. A short transfer is a different finding from a mismatch

Checked in that order, because the remedies are opposite:

- **short** — the connection dropped. Trying again fixes it.
- **length-correct mismatch** — the bytes arrived complete and altered. Trying again over the same
  route usually will not fix it, and the cause is local anti-virus or an inspecting proxy.

A digest comparison alone cannot tell these apart, and it reports the second for both. ollama's
whole user-facing message is `digest mismatch, file must be downloaded again`
([#941](https://github.com/ollama/ollama/issues/941), 46 reactions, still open) — which instructs
somebody behind a rewriting proxy to do the one thing that cannot help. The same ordering rule is
already in this repository for models.

### D4. Nothing survives a refusal

The staging directory is deleted with the archive. A rejected download left on disk is a cache of
bad bytes, and verification happens *before* extraction so a refusal never touches an
already-installed payload.

### D5. Extraction succeeding with no `llama-server` is reported as anti-virus, not as corruption

By that point the archive has been verified, so "corrupt" is a claim that is known to be false. On
Windows the overwhelming cause is a security product removing the extracted binary: llama.cpp
[#15874](https://github.com/ggml-org/llama.cpp/issues/15874) is Defender blocking the release zip
outright, and ollama [#2519](https://github.com/ollama/ollama/issues/2519),
[#2648](https://github.com/ollama/ollama/issues/2648) and
[#3745](https://github.com/ollama/ollama/issues/3745) are the same family against the worker
executable. The upstream binaries are unsigned, which is why this happens at all.

### D6. What was verified is recorded, and `rin doctor` shows it

```
  Backend
    llama.cpp b10107
    installed at C:\Users\<user>\AppData\Local\Rodel.Inference\runtimes\llama\b10107-win-cuda-13.3-x64
    verified  sha256:ee48a48839f07b8ac3b5929783bf0320dc370e7ff6cfa567473c8ca11c9b2336
```

A security check that leaves no trace cannot be observed, and one that cannot be observed can stop
happening without anybody noticing. The record is written once at install and read back — never
recomputed, because hashing the payload on every `doctor` run would cost hundreds of megabytes of
reading to restate a decision already made.

A payload installed before this existed has no record, and that is reported as `unknown` rather than
as `unverified` — the same distinction ADR 0009 makes between an empty accelerator list and an
absent one.

### D7. The digest rule is not shared with the model store

`Runtime.LlamaCpp` references only `Abstractions`. Sharing `ModelStoreLayout.TryNormalizeDigest`
would mean either a new dependency edge onto `Core` or putting a private validation rule into the
zero-dependency ABI floor, and the two uses differ anyway: the store's produces a **file name** and
accepts a hyphen separator, because a colon is not a legal path character on Windows. That
concession belongs to file names and must not widen what is accepted from the network — a test
pins exactly that.

## Consequences

- A build whose release API returns no digest cannot be installed. Measured against every release
  checked, including four-month-old ones, this does not currently arise.
- One extra field is read from the release feed; no extra request.
- Payloads installed before this change keep working and report `verified unknown`.
- The `cudart-*` assets published beside the CUDA archives are still not downloaded — unchanged by
  this work, and noted here because they are the obvious next question when reading the asset list.

> **Update (2026-07-28).** A verified payload is not the same as an *obtainable* one. Upstream tags a
> release when the commit lands and uploads the binaries afterwards, so "the newest build" is
> periodically a release with **no assets at all** — measured on `b10156`, which had zero. Treating
> that as fatal made a machine holding two complete, verified payloads unable to load any model,
> reporting only `'…' failed to start.` The resolver now moves to the next candidate when one cannot
> be fetched, and falls back to the newest already-installed build when none can, saying which and
> why. Verification is unchanged: a payload that was never verified is still never run — the fallback
> can only select something that already passed.
