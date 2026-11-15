# Security

Rodel.Inference is preview software. Security fixes target the current `main` branch; no older
release has a maintained security-support commitment.

## Reporting a vulnerability

Use GitHub's **Security → Report a vulnerability** private reporting feature on
[Richasy/Rodel.Inference](https://github.com/Richasy/Rodel.Inference/security/advisories/new).
If private reporting is unavailable, use the contact channel on the
[maintainer's profile](https://github.com/Richasy) to request a private discussion before sending
details. Do not put exploit instructions, credentials or private model data in a public issue.

Include the affected revision, operating system and backend, a minimal reproduction, expected
impact and sanitized logs. A small reproducer that avoids downloading a large model is especially
useful. Response times are best-effort; there is no response-time guarantee or bug-bounty program.

## Trust boundaries

- The HTTP service binds to loopback by default. A non-loopback binding requires an API key.
  Use TLS termination and an appropriate network boundary for remote access. A key is not a
  replacement for transport encryption.
- Loopback requests must use a localhost or loopback-IP Host header. Browser requests from other
  origins are rejected before body parsing; POST endpoints require a JSON media type. No general
  cross-origin browser API is provided.
- Native workers are separate processes. Process supervision and Windows Job Objects manage
  lifetime; they do not make a worker a security sandbox. Only run model files and locally
  supplied backend binaries you trust.
- Downloaded payloads are checked against registry-published digests before extraction. Integrity
  checks do not establish that upstream code or model content is harmless.
- Model manifests record source revisions and applicable model-license acceptance. Those records
  do not grant rights to third-party weights, voice recordings or generated content.
- Review logs before sharing them. Model references, local paths and native error messages can
  reveal information about the machine even when API keys and prompt bodies are omitted.

The dependency notices are in [THIRD-PARTY-NOTICES.txt](THIRD-PARTY-NOTICES.txt). Keep them with
redistributed NativeAOT outputs and packages.
