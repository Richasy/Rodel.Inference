$ErrorActionPreference = 'Stop'
$repository = Split-Path -Parent $PSScriptRoot
$json = & dotnet list (Join-Path $repository 'Rodel.Inference.slnx') package --vulnerable --include-transitive --format json
if ($LASTEXITCODE -ne 0) { throw 'Dependency advisory lookup failed.' }
$report = ($json -join [Environment]::NewLine) | ConvertFrom-Json
if ($report.problems) { throw 'Dependency advisories could not be checked for every project.' }
$affected = @(
    foreach ($project in $report.projects) {
        foreach ($framework in $project.frameworks) {
            @($framework.topLevelPackages) + @($framework.transitivePackages) |
                Where-Object { $_ -and $_.vulnerabilities } |
                ForEach-Object { "$($_.id) $($_.resolvedVersion)" }
        }
    }
)
if ($affected.Count -gt 0) { throw "Dependency advisories must be resolved: $($affected -join ', ')" }
Write-Output 'No known NuGet dependency vulnerabilities were reported.'
