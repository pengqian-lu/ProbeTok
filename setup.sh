#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

SKIP_DEPS="${PROBETOK_SKIP_DEPS:-0}"
SKIP_TESTS="${PROBETOK_SKIP_TESTS:-0}"
SKIP_CUDA="${PROBETOK_SKIP_CUDA_PKGS:-0}"

for arg in "$@"; do
  case "$arg" in
    --no-venv)
      echo "[probetok] Note: --no-venv is deprecated (setup.sh never creates a venv)." >&2
      ;;
    --skip-deps) SKIP_DEPS=1 ;;
    --skip-tests) SKIP_TESTS=1 ;;
    --skip-cuda|--skip-torch) SKIP_CUDA=1 ;;
    -h|--help)
      echo "Usage: bash setup.sh [--skip-deps] [--skip-tests] [--skip-torch|--skip-cuda]"
      echo "  Note: setup.sh installs into the currently active Python environment."
      echo "  --skip-torch/--skip-cuda skips installing torch (other deps incl. accelerate are still installed)."
      exit 0
      ;;
    *)
      echo "Unknown option: $arg" >&2
      exit 2
      ;;
  esac
done

if [[ -n "${PYTHON:-}" ]]; then
  PY="$PYTHON"
elif command -v python >/dev/null 2>&1; then
  PY="python"
else
  PY="python3"
fi

if [[ "$SKIP_DEPS" != "1" ]]; then
  if [[ "$SKIP_CUDA" == "1" ]]; then
    "$PY" -m pip install "transformers>=5.6.0" "safetensors>=0.7.0" "huggingface-hub>=1.0.0" "accelerate>=1.0.0" "numpy>=2.0.0" "pytest>=8.0.0"
  else
    "$PY" -m pip install -r requirements.txt
  fi
fi

"$PY" -m pip install --no-build-isolation --no-deps -e .

if [[ "$SKIP_TESTS" != "1" ]]; then
  echo "[probetok] setup complete. Running CPU self-tests..."
  "$PY" -m pytest -q tests/
else
  echo "[probetok] editable package installed (--skip-tests)."
fi
