<#
.SYNOPSIS
    Publishes the standalone ONNX worker (NativeAOT), injects it into the Server publish output and
    the Rodel.Inference NuGet package, and verifies both placements.

.DESCRIPTION
    A NativeAOT executable cannot be built inside another project's `dotnet publish` or `dotnet pack`,
    so the worker is published separately here and its path handed to the two projects through the
    $(RinOnnxWorkerBinary) MSBuild property (see ADR 0022 D15). This is the packaging verification the
    ordinary cross-platform build deliberately does not perform: it is Windows-only and gated behind
    running this script, so a plain `dotnet build` / `dotnet pack` stays green without it.

    No binary is committed; everything is produced under bin/ and artifacts/ at run time.

.PARAMETER Configuration
    Build configuration. Defaults to Release.

.PARAMETER Rid
    The runtime identifier the worker and server are published for. Defaults to win-x64.
#>
[CmdletBinding()]
param(
    [string]$Configuration = 'Release',
    [string]$Rid = 'win-x64'
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot

function Step($message) { Write-Host "==> $message" -ForegroundColor Cyan }

if ($Rid -ne 'win-x64') {
    throw "The CUDA-first ONNX worker package currently publishes only win-x64, not '$Rid'."
}

# 1. Publish the worker as a NativeAOT executable.
Step "Publishing rin-onnx-worker ($Rid, $Configuration, NativeAOT)"
$workerProject = Join-Path $repo 'src/Rodel.Inference.Worker.Onnx/Rodel.Inference.Worker.Onnx.csproj'
dotnet publish $workerProject -c $Configuration -r $Rid | Out-Host
$workerPublishDir = Join-Path $repo "bin/Rodel.Inference.Worker.Onnx/$Configuration/net10.0/$Rid/publish"
$workerBinary = Join-Path $workerPublishDir 'rin-onnx-worker.exe'
if (-not (Test-Path $workerBinary)) {
    throw "The worker binary was not produced at '$workerBinary'."
}
$workerSize = [math]::Round((Get-Item $workerBinary).Length / 1MB, 2)
Step "Worker published: $workerBinary ($workerSize MB)"

# 2. Publish the Server and confirm the worker lands beside rin.exe.
Step "Publishing the Server with the worker injected"
$serverProject = Join-Path $repo 'src/Rodel.Inference.Server/Rodel.Inference.Server.csproj'
dotnet publish $serverProject -c $Configuration -r $Rid "-p:RinOnnxWorkerBinary=$workerBinary" | Out-Host
$serverPublishDir = Join-Path $repo "bin/Rodel.Inference.Server/$Configuration/net10.0/$Rid/publish"
$besideRin = Join-Path $serverPublishDir 'rin-onnx-worker.exe'
if (-not (Test-Path (Join-Path $serverPublishDir 'rin.exe'))) {
    throw "rin.exe was not produced in the Server publish output."
}
if (-not (Test-Path $besideRin)) {
    throw "rin-onnx-worker.exe was not placed beside rin.exe in '$serverPublishDir'."
}
Step "Verified: rin-onnx-worker.exe is beside rin.exe"

# 3. Pack every packable project and confirm the facade carries the worker. Packing only the facade
# produces a nupkg whose project-reference dependencies do not exist in the output feed, so a file
# inspection passes while an external consumer cannot restore it.
Step "Packing all Rodel.Inference packages with the worker injected"
$packOutput = Join-Path $repo 'artifacts/packages'
New-Item -ItemType Directory -Force -Path $packOutput | Out-Null
$packProjects = @(
    'src/Rodel.Inference.Abstractions/Rodel.Inference.Abstractions.csproj',
    'src/Rodel.Inference.Core/Rodel.Inference.Core.csproj',
    'src/Rodel.Inference.Payloads/Rodel.Inference.Payloads.csproj',
    'src/Rodel.Inference.Runtime.LlamaCpp/Rodel.Inference.Runtime.LlamaCpp.csproj',
    'src/Rodel.Inference.Runtime.OnnxRuntimeGenAI/Rodel.Inference.Runtime.OnnxRuntimeGenAI.csproj',
    'src/Rodel.Inference/Rodel.Inference.csproj'
)
foreach ($relativeProject in $packProjects) {
    $project = Join-Path $repo $relativeProject
    dotnet pack $project -c $Configuration "-p:RinOnnxWorkerBinary=$workerBinary" -o $packOutput | Out-Host
}

$nupkg = Get-ChildItem $packOutput -Filter 'Rodel.Inference.*.nupkg' |
    Where-Object { $_.Name -match '^Rodel\.Inference\.\d' -and $_.Name -notmatch '\.symbols\.' } |
    Sort-Object LastWriteTime -Descending |
    Select-Object -First 1
if ($null -eq $nupkg) {
    throw "No Rodel.Inference package was produced in '$packOutput'."
}

Add-Type -AssemblyName System.IO.Compression.FileSystem
$expectedEntry = 'runtimes/win-x64/native/rin-onnx-worker.exe'
$archive = [System.IO.Compression.ZipFile]::OpenRead($nupkg.FullName)
try {
    $entry = $archive.Entries | Where-Object { $_.FullName -eq $expectedEntry }
    if ($null -eq $entry) {
        throw "The package '$($nupkg.Name)' does not contain '$expectedEntry'."
    }
    $packedSize = [math]::Round($entry.Length / 1MB, 2)
}
finally {
    $archive.Dispose()
}
Step "Verified: $($nupkg.Name) contains $expectedEntry ($packedSize MB)"

Step "Packaging verification succeeded."
