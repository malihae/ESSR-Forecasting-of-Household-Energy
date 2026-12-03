#!/usr/bin/env bash
# Deploy this project to Vercel.
#
# One-time setup, either:
#   npx vercel login
# or create a token at https://vercel.com/account/tokens and:
#   export VERCEL_TOKEN=...
#
# Then:
#   bash scripts/deploy_vercel.sh
#
# The first run asks for a project name and scope; --yes accepts the defaults.
# Later runs update the same project.

set -euo pipefail

cd "$(dirname "$0")/.."

if ! command -v node >/dev/null 2>&1; then
  echo "error: Node.js is required (npx runs the Vercel CLI)." >&2
  exit 1
fi

# Keep the CLI download out of the repository and off a full system drive.
export npm_config_cache="${npm_config_cache:-$PWD/.cache/npm}"
mkdir -p "$npm_config_cache"

if ! npx --yes vercel@latest whoami >/dev/null 2>&1; then
  cat >&2 <<'EOF'
Not signed in to Vercel.

Sign in once:
    npx vercel login

or create a token (https://vercel.com/account/tokens) and run:
    VERCEL_TOKEN=... bash scripts/deploy_vercel.sh

Do not commit the token.
EOF
  exit 1
fi

echo "Deploying to Vercel (production)..."
npx --yes vercel@latest deploy --prod --yes
