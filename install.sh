#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
root=$(pwd -P)
mkdir -p .runtime/tmp
export TMPDIR="${TMPDIR:-$root/.runtime/tmp}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$root/.runtime/uv-cache}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$root/.runtime/python}"
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-300}"
required_uv=0.13.7
if command -v uv >/dev/null 2>&1 && printf '%s\n%s\n' "$required_uv" "$(uv --version | cut -d' ' -f2)" | sort -VC; then
  uv_bin=$(command -v uv)
else
  uv_bin="$root/.runtime/tools/uv"
  if [[ ! -x "$uv_bin" ]]; then
    mkdir -p "$root/.runtime/tools"
    installer=$(mktemp "$TMPDIR/newtonbench-uv-XXXXXX")
    trap 'rm -f -- "$installer"' EXIT
    curl -fsSL --retry 3 "https://astral.sh/uv/$required_uv/install.sh" -o "$installer"
    UV_UNMANAGED_INSTALL="$root/.runtime/tools" sh "$installer"
  fi
fi
"$uv_bin" python install --no-bin 3.12.12 3.10.19
UV_PROJECT_ENVIRONMENT="$root/.venv" "$uv_bin" sync --locked
(cd planner && UV_PROJECT_ENVIRONMENT="$root/planner/.venv" "$uv_bin" sync --locked)
"$uv_bin" pip install --python "$root/.venv/bin/python" --target "$root/.rtx" \
  --no-deps --require-hashes -r "$root/runtime/kit-requirements.txt"
printf '%s\n' 'Installation complete. Use ./collect --list to see the tasks.'
