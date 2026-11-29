#!/usr/bin/env bash
# One-shot publisher: creates a PUBLIC GitHub repo from this folder and pushes it.
# Requires: git, and the GitHub CLI (https://cli.github.com) logged in via `gh auth login`.
# Usage:   scripts/publish.sh [repo-name]      (default: pyflow)
set -euo pipefail

REPO="${1:-pyflow}"
cd "$(dirname "$0")/.."

command -v gh >/dev/null || { echo "Install the GitHub CLI first: https://cli.github.com"; exit 1; }
gh auth status >/dev/null || { echo "Run: gh auth login"; exit 1; }

OWNER="$(gh api user --jq .login)"
ID="$(gh api user --jq .id)"

# Replace the OWNER placeholder in links/badges with your GitHub username.
grep -rl "OWNER/pyflow" --exclude-dir=.git --exclude=publish.sh . | while read -r f; do
  sed -i.bak "s#OWNER/pyflow#${OWNER}/${REPO}#g" "$f" && rm -f "$f.bak"
done

# Anonymous commit identity (GitHub's no-reply address; no real name or email in history).
git init -q -b main
git config user.name "${OWNER}"
git config user.email "${ID}+${OWNER}@users.noreply.github.com"
git add -A
git commit -q -m "Initial commit: PyFlow 0.2.0"

gh repo create "${OWNER}/${REPO}" --public --source=. --remote=origin --push \
  --description "Adaptive, memory-aware data-processing engine in pure Python (adaptive shuffle, skew handling, budgeted spilling)"

gh repo edit "${OWNER}/${REPO}" \
  --add-topic python --add-topic dataframe --add-topic data-engineering \
  --add-topic distributed-systems --add-topic spark --add-topic query-engine \
  --add-topic open-source --enable-issues --enable-discussions || true

echo "Published: https://github.com/${OWNER}/${REPO}"
