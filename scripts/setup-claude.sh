#!/usr/bin/env bash
# One-time Claude Code setup for ClipTread on macOS, Linux or Git Bash.
# Installs the agent-skills plugin (https://github.com/addyosmani/agent-skills, MIT)
# for this repo. Safe to run again: it skips what is already installed.
#
# Run from anywhere inside the repo:  bash scripts/setup-claude.sh
set -euo pipefail

marketplace=addy-agent-skills
marketplace_url=https://github.com/addyosmani/agent-skills.git
plugin="agent-skills@${marketplace}"

command -v claude >/dev/null || {
  echo "Claude Code is not installed or not on PATH. See https://code.claude.com/docs/en/setup" >&2
  exit 1
}
command -v git >/dev/null || { echo "git is not installed or not on PATH." >&2; exit 1; }

# Work from the repo root so --scope project lands in this repo.
cd "$(dirname "$0")/.."

# Clone GitHub over HTTPS even without SSH keys. This only applies to git
# commands started by this script; your global git config is not changed.
export GIT_CONFIG_COUNT=1
export GIT_CONFIG_KEY_0=url.https://github.com/.insteadOf
export GIT_CONFIG_VALUE_0=git@github.com:

if claude plugin marketplace list 2>/dev/null | grep -q "$marketplace"; then
  echo "Marketplace $marketplace already added, updating it."
  claude plugin marketplace update "$marketplace"
else
  echo "Adding marketplace $marketplace ..."
  claude plugin marketplace add "$marketplace_url"
fi

echo "Installing $plugin for this project ..."
claude plugin install "$plugin" --scope project

echo
echo "Done. Start Claude Code in this folder (or run /reload-plugins in an open session)."
echo "Try /spec, /plan, /build, /test, /review (or /agent-skills:review) and /ship."
