param(
    [Parameter(Mandatory=$true)]
    [string]$BrotatoSrcDir,
    [string]$ModName = "Author-NeuroTato"
)

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$SourceModDir = Join-Path $RepoRoot "mod\mods-unpacked\$ModName"
$TargetParent = Join-Path (Resolve-Path $BrotatoSrcDir).Path "mods-unpacked"
$TargetLink = Join-Path $TargetParent $ModName

if (-not (Test-Path $SourceModDir)) {
    throw "Mod source directory not found: $SourceModDir"
}

if (-not (Test-Path $TargetParent)) {
    New-Item -ItemType Directory -Path $TargetParent | Out-Null
}

if (Test-Path $TargetLink) {
    Write-Host "[NeuroTato] Removing existing link/folder: $TargetLink"
    cmd /c rmdir "$TargetLink"
}

cmd /c mklink /J "$TargetLink" "$SourceModDir"
if ($LASTEXITCODE -ne 0) {
    throw "Failed to create directory junction."
}

Write-Host "[NeuroTato] Linked successfully:"
Write-Host "  $TargetLink  -->  $SourceModDir"
