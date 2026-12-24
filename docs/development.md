# Development

## Requirements

- Install the .NET 10 SDK selected by [global.json](../global.json). Use the patched SDK version
  recorded there; NativeAOT embeds runtime code into the resulting executable.
- Windows x64 is the primary validation environment. NativeAOT publishing requires the Visual
  Studio Desktop development with C++ workload and a Windows SDK.
- PowerShell 7 runs the build scripts. The documentation site uses Node.js 24 and npm.
- Source builds restore from public NuGet and npm registries. Models and native backends are
  acquired separately when used; the headless tests do not need model weights or a GPU.

## Restore, format, build and test

Run commands from the repository root:

```powershell
dotnet restore Rodel.Inference.slnx
pwsh ./build/check-style.ps1 -Fix
pwsh ./build/check-style.ps1
dotnet build Rodel.Inference.slnx
dotnet test Rodel.Inference.slnx
pwsh ./build/check-dependencies.ps1
```

Omit `-Fix` to verify formatting without modifying files. The shared EditorConfig follows the C#
authoring conventions of Rodel.MinecraftLauncher at commit `6758b1d`, while preserving this project's
public API analyzer, zero-warning build and NativeAOT requirements. It does not copy application code,
the launcher's license or its broad diagnostic suppressions. See [CONTRIBUTING.md](../CONTRIBUTING.md).

Production projects generate XML documentation and reject missing externally visible API comments.
Tests do not publish an XML API. Comments on internal protocol/native data describe semantics and
ownership rather than mechanically repeating property names.

The .NET 10 test runner is Microsoft.Testing.Platform. Do not add `--nologo` to `dotnet test`; it is
forwarded to the test application and can result in zero executed tests.

## NativeAOT CLI

```powershell
dotnet publish src/Rodel.Inference.Server/Rodel.Inference.Server.csproj -c Release -r win-x64
.\bin\Rodel.Inference.Server\Release\net10.0\win-x64\publish\rin.exe --help
```

Do not pass `-p:PublishAot=true` globally: each executable owns its AOT setting, and a global property
also reaches referenced libraries. Native debug records use a portable PDB filename rather than a
build-machine path. Keep `LICENSE`, `NOTICE` and `THIRD-PARTY-NOTICES.txt` with published outputs.

## Package and publish validation

The facade has dependencies on all backend packages. A source build or facade-only package is not
the complete distribution. Publish the ONNX worker and pack the dependency closure with:

```powershell
pwsh ./build/pack-onnx-worker.ps1
```

This Windows x64 script publishes the worker and CLI, verifies worker placement, packs all seven
NuGet projects into `artifacts/packages`, checks license/readme assets, and builds an external
consumer with an isolated package cache. NuGet.org remains available for third-party dependencies;
Rodel packages must come from the generated local feed. Every native command's exit code is checked
before inspecting outputs, so old artifacts cannot hide a failed build.

Source consumers can instead reference `src/Rodel.Inference/Rodel.Inference.csproj`. For local
package testing before publishing to NuGet.org, configure the generated local feed alongside
NuGet.org and add the preview version of `Rodel.Inference`.

## Documentation site

```powershell
cd website
npm ci
npm audit --audit-level=low
npm run lint
npm run types:check
npm run build
npm run check:static
```

Use `npm run dev` for local editing and `npm run package:static` to generate a clean Nginx static
release bundle (see [`website/README.md`](../website/README.md)). User documentation and the root
README have matching English and Simplified Chinese content. Examples must match actual commands and
API signatures; runtime output must come from real runs.

## Repository checks

PR and main-branch validation runs Windows build/test/style/dependency checks, NativeAOT packaging
and an isolated consumer, plus the bilingual site checks. It does not download models or certify
model quality, performance or every accelerator backend.

Keep source, fixtures and published assets separate. Do not commit generated binaries, model files,
logs, local credentials, personal paths or test output. Review third-party notices when dependencies
or the SDK runtime change. Report security concerns through [SECURITY.md](../SECURITY.md).
