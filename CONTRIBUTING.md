# Contributing to Rodel.Inference

Thank you for helping make local inference practical for .NET applications.

## Start with the behavior

Open an issue for a substantial feature or an architectural change. Describe the task, expected
behavior, backend and hardware involved. For a bug, include a small reproduction and sanitized
logs; omit prompts, model data, tokens and personal paths unless necessary and safe to share.
Report security issues privately as described in [SECURITY.md](SECURITY.md).

The source-build requirements and commands are in [docs/development.md](docs/development.md).
Read [AGENTS.md](AGENTS.md) and the [source map](docs/source-tree.md) before moving responsibilities
between projects. A native inference kernel must remain outside the control-plane process.

## C# conventions

The repository follows the authoring conventions of Rodel.MinecraftLauncher, adapted for this
library's API and AOT requirements:

- Four spaces, file-scoped namespaces, Allman braces, `var` and `string.Empty` where valid.
- Place imports outside namespaces without separate System/non-System groups.
- Preserve the MIT file header. Use PascalCase for types and public members, `I` for interfaces,
  and the existing `_camelCase` private-field convention.
- Document externally visible APIs with meaningful XML comments; builds reject missing comments.
  Document internal ownership, protocol fields and lifetime constraints where they explain behavior.
  Use `inheritdoc` only for an actual inherited or implemented contract.
- Keep cancellation and disposal explicit. Libraries should not capture a caller's synchronization
  context unnecessarily. Keep fixed JSON contracts typed and source-generated for NativeAOT.
- Maintain the public API declaration files when changing a packable project's public surface.

[.editorconfig](.editorconfig), the compiler and analyzers are authoritative. Run
`pwsh ./build/check-style.ps1 -Fix` to apply the shared formatter; omit `-Fix` to verify.
Generated source stays in `obj/`; do not hand-edit or commit it.

## Tests and documentation

Add regression tests for real failure modes and changed contracts. State what failure the test
detects, exercise the production boundary, and use synthetic data or a scripted worker when that
proves the behavior. Native integration checks must clean up their owned processes.
Avoid tests that merely repeat a getter, string label or framework implementation.

Update user-facing documentation in **English and Simplified Chinese** in the same PR. Keep
README.md and README.zh-CN.md aligned. Architecture decisions and engineering documents are
English. Distinguish implemented behavior, unit/contract coverage and actual native validation.

## Pull requests

Fork the repository and create a focused branch. Maintainers use an independent worktree and
`richasy/<slug>` branches; the main checkout stays on `main`. Submit a PR against `main` and
describe the problem, resulting behavior, validation and material limitations.

Before committing, verify formatting, a zero-warning solution build, all tests and any affected
documentation build. Changes to publishing or native runtime paths also require the appropriate
NativeAOT and package-consumer checks in the development guide. PR validation automates the core
checks, but does not establish model quality or GPU coverage.

Maintainers squash-merge accepted PRs and remove completed feature branches. Never commit
credentials, downloaded model/backend binaries, personal configuration, build output or real user
data. Contributed project-authored material is covered by the repository's [MIT License](LICENSE);
preserve third-party licenses and attribution.
