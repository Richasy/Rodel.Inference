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
    [string]$Rid = 'win-x64',
    [string]$NuGetSource = 'https://api.nuget.org/v3/index.json'
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot

function Step($message) { Write-Host "==> $message" -ForegroundColor Cyan }

function Get-MsBuildProperty([string]$Project, [string]$Property, [string[]]$ExtraArgs = @()) {
    $value = (& dotnet msbuild $Project @ExtraArgs "-getProperty:$Property" | Out-String).Trim()
    if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($value)) {
        throw "Could not resolve MSBuild property '$Property' for '$Project'."
    }
    return $value
}

function Resolve-MsBuildDirectory([string]$Project, [string]$Property, [string[]]$ExtraArgs = @()) {
    $raw = Get-MsBuildProperty -Project $Project -Property $Property -ExtraArgs $ExtraArgs
    $projectDir = Split-Path -Parent $Project
    return [IO.Path]::GetFullPath([IO.Path]::Combine($projectDir, $raw)).TrimEnd(
        [IO.Path]::DirectorySeparatorChar,
        [IO.Path]::AltDirectorySeparatorChar)
}

if ($Rid -ne 'win-x64') {
    throw "The CUDA-first ONNX worker package currently publishes only win-x64, not '$Rid'."
}

# 1. Publish the worker as a NativeAOT executable.
Step "Publishing rin-onnx-worker ($Rid, $Configuration, NativeAOT)"
$workerProject = Join-Path $repo 'src/Rodel.Inference.Worker.Onnx/Rodel.Inference.Worker.Onnx.csproj'
dotnet publish $workerProject -c $Configuration -r $Rid | Out-Host
if ($LASTEXITCODE -ne 0) { throw 'ONNX worker publication failed.' }
$workerPublishDir = Resolve-MsBuildDirectory -Project $workerProject -Property 'PublishDir' -ExtraArgs @(
    "-p:Configuration=$Configuration",
    "-p:RuntimeIdentifier=$Rid"
)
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
if ($LASTEXITCODE -ne 0) { throw 'Server publication failed.' }
$serverPublishDir = Resolve-MsBuildDirectory -Project $serverProject -Property 'PublishDir' -ExtraArgs @(
    "-p:Configuration=$Configuration",
    "-p:RuntimeIdentifier=$Rid"
)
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
    'src/Rodel.Inference.Runtime.AudioCpp/Rodel.Inference.Runtime.AudioCpp.csproj',
    'src/Rodel.Inference.Runtime.LlamaCpp/Rodel.Inference.Runtime.LlamaCpp.csproj',
    'src/Rodel.Inference.Runtime.OnnxRuntimeGenAI/Rodel.Inference.Runtime.OnnxRuntimeGenAI.csproj',
    'src/Rodel.Inference/Rodel.Inference.csproj'
)
foreach ($relativeProject in $packProjects) {
    $project = Join-Path $repo $relativeProject
    dotnet pack $project -c $Configuration "-p:RinOnnxWorkerBinary=$workerBinary" -o $packOutput | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "Package creation failed: $relativeProject" }
}

$facadeProject = Join-Path $repo 'src/Rodel.Inference/Rodel.Inference.csproj'
$packageVersion = Get-MsBuildProperty -Project $facadeProject -Property 'PackageVersion'
$consumerTargetFramework = Get-MsBuildProperty -Project $facadeProject -Property 'TargetFramework'
$nupkg = Get-Item -LiteralPath (Join-Path $packOutput "Rodel.Inference.$packageVersion.nupkg")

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

$expectedNugetAssets = @{
    'icon.png'        = [IO.File]::ReadAllBytes((Join-Path $repo 'build/nuget/icon.png'))
    'README.md'       = [IO.File]::ReadAllBytes((Join-Path $repo 'build/nuget/README.md'))
    'README.zh-CN.md' = [IO.File]::ReadAllBytes((Join-Path $repo 'build/nuget/README.zh-CN.md'))
}
foreach ($relativeProject in $packProjects) {
    $packageId = [IO.Path]::GetFileNameWithoutExtension($relativeProject)
    $packagePath = Join-Path $packOutput "$packageId.$packageVersion.nupkg"
    $archive = [IO.Compression.ZipFile]::OpenRead($packagePath)
    try {
        foreach ($required in @('icon.png', 'README.md', 'README.zh-CN.md', 'LICENSE', 'NOTICE', 'THIRD-PARTY-NOTICES.txt')) {
            $entry = $archive.GetEntry($required)
            if ($null -eq $entry) { throw "$packageId is missing $required." }
            if ($expectedNugetAssets.ContainsKey($required)) {
                $ms = New-Object System.IO.MemoryStream
                $stream = $entry.Open()
                try { $stream.CopyTo($ms) } finally { $stream.Dispose() }
                $actualBytes = $ms.ToArray()
                $ms.Dispose()
                if (-not [System.Linq.Enumerable]::SequenceEqual($actualBytes, $expectedNugetAssets[$required])) {
                    throw "$packageId packed '$required' does not match build/nuget/$required."
                }
            }
        }
    }
    finally { $archive.Dispose() }
}
foreach ($published in @($workerPublishDir, $serverPublishDir)) {
    foreach ($required in @('LICENSE', 'NOTICE', 'THIRD-PARTY-NOTICES.txt')) {
        if (-not (Test-Path -LiteralPath (Join-Path $published $required))) { throw "Published output is missing $required." }
    }
}

# Outside the repository so Directory.Build.props and central package versions cannot leak into
# the consumer. A fresh cache and source mapping prevent an older public/local package masking gaps.
$consumer = Join-Path ([IO.Path]::GetTempPath()) ('rin-package-consumer-' + [Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $consumer | Out-Null
$feedXml = [Security.SecurityElement]::Escape($packOutput)
$nugetSourceXml = [Security.SecurityElement]::Escape($NuGetSource)
[IO.File]::WriteAllText((Join-Path $consumer 'nuget.config'), @"
<configuration>
  <packageSources><clear /><add key="local" value="$feedXml" /><add key="nuget.org" value="$nugetSourceXml" /></packageSources>
  <packageSourceMapping>
    <packageSource key="local"><package pattern="Rodel.Inference*" /></packageSource>
    <packageSource key="nuget.org"><package pattern="*" /></packageSource>
  </packageSourceMapping>
</configuration>
"@)
$consumerProject = Join-Path $consumer 'Consumer.csproj'
[IO.File]::WriteAllText($consumerProject, @"
<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup><OutputType>Exe</OutputType><TargetFramework>$consumerTargetFramework</TargetFramework><ImplicitUsings>enable</ImplicitUsings><Nullable>enable</Nullable></PropertyGroup>
  <ItemGroup><PackageReference Include="Rodel.Inference" Version="$packageVersion" /></ItemGroup>
</Project>
"@)
[IO.File]::WriteAllText((Join-Path $consumer 'Program.cs'), @'
using Microsoft.Extensions.AI;
using Rodel.Inference;
using Rodel.Inference.Runtime.AudioCpp;
Console.WriteLine(typeof(InferenceEngine).FullName);
Console.WriteLine(typeof(IChatClient).FullName);
Console.WriteLine(typeof(AudioCppRuntime).FullName);
'@)
dotnet restore $consumerProject --configfile (Join-Path $consumer 'nuget.config') --packages (Join-Path $consumer 'packages') -r $Rid | Out-Host
if ($LASTEXITCODE -ne 0) { throw "The isolated consumer could not restore. Inspect '$consumer'." }
dotnet build $consumerProject -c $Configuration -r $Rid --no-restore | Out-Host
if ($LASTEXITCODE -ne 0) { throw "The isolated consumer could not build. Inspect '$consumer'." }
$consumerOutput = Resolve-MsBuildDirectory -Project $consumerProject -Property 'OutputPath' -ExtraArgs @(
    "-p:Configuration=$Configuration",
    "-p:RuntimeIdentifier=$Rid"
)
if (-not (Get-ChildItem -LiteralPath $consumerOutput -Recurse -Filter 'rin-onnx-worker.exe')) {
    throw 'The worker was not copied into the external consumer output.'
}
Step 'Verified: isolated external consumer restored and built with the native worker.'
# Keep failed consumers for diagnosis; remove only this exact, verified task-owned temp directory.
$tempPrefix = [IO.Path]::GetFullPath([IO.Path]::GetTempPath()).TrimEnd([IO.Path]::DirectorySeparatorChar) + [IO.Path]::DirectorySeparatorChar
$resolvedConsumer = [IO.Path]::GetFullPath($consumer)
if (-not $resolvedConsumer.StartsWith($tempPrefix + 'rin-package-consumer-', [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Refusing to clean an unexpected consumer path.'
}
Remove-Item -LiteralPath $resolvedConsumer -Recurse -Force

Step "Packaging verification succeeded."
