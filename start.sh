#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
if ! command -v uv >/dev/null 2>&1; then
  if [[ -x "$HOME/.local/bin/uv" ]]; then
    export PATH="$HOME/.local/bin:$PATH"
  else
    echo 'Installing uv to download Python 3.12 and the locked dependencies...'
    curl --fail --location --proto '=https' --tlsv1.2 https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
  fi
fi
uv sync --frozen --no-dev --python 3.12
uv run --frozen --no-dev python -m celeris.submission verify
echo 'Opening http://127.0.0.1:8000/overview. Press Ctrl+C here to stop.'
uv run --frozen --no-dev python -m celeris.submission serve --open-browser
