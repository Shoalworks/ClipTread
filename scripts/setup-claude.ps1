# One-time Claude Code setup for ClipTread on Windows (PowerShell).
# Installs this repo's cliptread-setup plugin, which pulls in Addy Osmani's
# agent-skills plugin (https://github.com/addyosmani/agent-skills, MIT).
# Safe to run again.
#
# Same as typing this inside Claude Code:
#   /plugin install cliptread-setup --marketplace https://github.com/Shoalworks/ClipTread.git
#
# Run from anywhere inside the repo:
#   powershell -ExecutionPolicy Bypass -File scripts\setup-claude.ps1

# 'Continue', not 'Stop': Windows PowerShell 5.1 treats a native command's
# stderr as an error under 'Stop'. Each step checks $LASTEXITCODE instead.
$ErrorActionPreference = 'Continue'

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

# Refresh the marketplace first if an earlier run already added it.
$known = (& claude plugin marketplace list 2>$null) -join "`n"
if ($known -match 'cliptread') { & claude plugin marketplace update cliptread }

& claude plugin install cliptread-setup --marketplace https://github.com/Shoalworks/ClipTread.git --scope project
if ($LASTEXITCODE -ne 0) { Write-Host 'Install failed, see the message above.' -ForegroundColor Red; exit 1 }

Write-Host ''
Write-Host 'Done. Start Claude Code in this folder (or run /reload-plugins in an open session).' -ForegroundColor Green
Write-Host 'Try /spec, /plan, /build, /test, /agent-skills:review and /ship.'
