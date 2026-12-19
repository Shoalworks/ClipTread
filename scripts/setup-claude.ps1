# One-time Claude Code setup for ClipTread on Windows (PowerShell).
# Installs the agent-skills plugin (https://github.com/addyosmani/agent-skills, MIT)
# for this repo. Safe to run again: it skips what is already installed.
#
# Run from anywhere inside the repo:
#   powershell -ExecutionPolicy Bypass -File scripts\setup-claude.ps1

# 'Continue', not 'Stop': Windows PowerShell 5.1 treats a native command's
# stderr as an error under 'Stop'. Each step checks $LASTEXITCODE instead.
$ErrorActionPreference = 'Continue'

$Marketplace = 'addy-agent-skills'
$MarketplaceUrl = 'https://github.com/addyosmani/agent-skills.git'
$Plugin = "agent-skills@$Marketplace"

if (-not (Get-Command claude -ErrorAction SilentlyContinue)) {
    Write-Host 'Claude Code is not installed or not on PATH.' -ForegroundColor Red
    Write-Host 'Install it first: https://code.claude.com/docs/en/setup'
    exit 1
}
if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    Write-Host 'git is not installed or not on PATH. Install Git for Windows first.' -ForegroundColor Red
    exit 1
}

# Work from the repo root so --scope project lands in this repo.
Set-Location (Split-Path -Parent $PSScriptRoot)

# Clone GitHub over HTTPS even without SSH keys. This only applies to git
# commands started by this script; your global git config is not changed.
$env:GIT_CONFIG_COUNT = '1'
$env:GIT_CONFIG_KEY_0 = 'url.https://github.com/.insteadOf'
$env:GIT_CONFIG_VALUE_0 = 'git@github.com:'

$known = (& claude plugin marketplace list 2>$null) -join "`n"
if ($known -match [regex]::Escape($Marketplace)) {
    Write-Host "Marketplace $Marketplace already added, updating it."
    & claude plugin marketplace update $Marketplace
} else {
    Write-Host "Adding marketplace $Marketplace ..."
    & claude plugin marketplace add $MarketplaceUrl
}
if ($LASTEXITCODE -ne 0) { Write-Host 'Adding the marketplace failed.' -ForegroundColor Red; exit 1 }

Write-Host "Installing $Plugin for this project ..."
& claude plugin install $Plugin --scope project
if ($LASTEXITCODE -ne 0) { Write-Host 'Installing the plugin failed.' -ForegroundColor Red; exit 1 }

Write-Host ''
Write-Host 'Done. Start Claude Code in this folder (or run /reload-plugins in an open session).' -ForegroundColor Green
Write-Host 'Try /spec, /plan, /build, /test, /review (or /agent-skills:review) and /ship.'
