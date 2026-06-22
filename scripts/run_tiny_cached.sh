#!/usr/bin/env bash
set -euo pipefail

# Run the Tiny last-record baseline from reusable cache on an 8xH100 machine.
# By default this refuses to call prepare_data.py, because doing that on the GPU
# lease wastes most of the budget. Provide SLOWRUN_FINEWEB_CACHE as either a
# local path or URL to fineweb_data.tar.gz.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

RUN_NAME="${SLOWRUN_RUN_NAME:-baseline-reproduction}"
NPROC="${SLOWRUN_NPROC:-8}"
VENV_DIR="${SLOWRUN_VENV:-.venv}"
CACHE_DIR="${SLOWRUN_CACHE_DIR:-.slowrun-cache}"
DATA_DIR="${SLOWRUN_DATA_DIR:-fineweb_data}"
FINEWEB_CACHE="${SLOWRUN_FINEWEB_CACHE:-}"
WHEELHOUSE_CACHE="${SLOWRUN_WHEELHOUSE_CACHE:-}"
WHEELHOUSE_DIR="$CACHE_DIR/wheelhouse"

mkdir -p "$CACHE_DIR"

fetch() {
  local src="$1"
  local dst="$2"
  if [[ -z "$src" ]]; then
    return 1
  fi
  if [[ "$src" == http://* || "$src" == https://* ]]; then
    if command -v curl >/dev/null 2>&1; then
      curl -fL "$src" -o "$dst"
    elif command -v wget >/dev/null 2>&1; then
      wget -O "$dst" "$src"
    else
      echo "need curl or wget to download $src" >&2
      return 1
    fi
  else
    cp "$src" "$dst"
  fi
}

python3 -m venv "$VENV_DIR"
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

if [[ -n "$WHEELHOUSE_CACHE" && ! -d "$WHEELHOUSE_DIR" ]]; then
  fetch "$WHEELHOUSE_CACHE" "$CACHE_DIR/wheelhouse.tar.gz"
  tar -C "$CACHE_DIR" -xzf "$CACHE_DIR/wheelhouse.tar.gz"
fi

if [[ -d "$WHEELHOUSE_DIR" ]]; then
  python -m pip install --no-index --find-links "$WHEELHOUSE_DIR" -r requirements.txt
else
  python -m pip install -r requirements.txt
fi

if ! python scripts/verify_fineweb_data.py "$DATA_DIR"; then
  if [[ -z "$FINEWEB_CACHE" ]]; then
    echo "No valid $DATA_DIR cache found." >&2
    echo "Set SLOWRUN_FINEWEB_CACHE to fineweb_data.tar.gz before renting GPUs." >&2
    echo "Refusing to run prepare_data.py on the 8xH100 lease." >&2
    exit 2
  fi
  fetch "$FINEWEB_CACHE" "$CACHE_DIR/fineweb_data.tar.gz"
  tar -xzf "$CACHE_DIR/fineweb_data.tar.gz"
  python scripts/verify_fineweb_data.py "$DATA_DIR"
fi

export WANDB_MODE=disabled
export WANDB_DISABLED=true
export HF_HUB_DISABLE_PROGRESS_BARS=1
unset WANDB_API_KEY || true

mkdir -p "runs/$RUN_NAME"

torchrun --standalone --nproc_per_node="$NPROC" tiny/train.py \
  --run-name "$RUN_NAME" \
  --input_bin "$DATA_DIR/fineweb_train.pt" \
  --input_val_bin "$DATA_DIR/fineweb_val.pt" \
  --output_json "runs/$RUN_NAME/result.json"
