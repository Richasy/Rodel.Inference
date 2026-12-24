[CmdletBinding()]
param([switch]$Fix)

$ErrorActionPreference = 'Stop'
$repository = Split-Path -Parent $PSScriptRoot
$solution = Join-Path $repository 'Rodel.Inference.slnx'
$arguments = @('format', $solution, '--no-restore')
if (-not $Fix) { $arguments += '--verify-no-changes' }
& dotnet @arguments
if ($LASTEXITCODE -ne 0) { throw 'C# code does not match the repository style and analyzer rules.' }
