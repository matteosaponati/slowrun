#!/usr/bin/env bash
set -euo pipefail

# Run the Tiny baseline/proxy from reusable cache on a GPU machine.
# By default this refuses to call prepare_data.py, because doing that on the GPU
# lease wastes most of the budget. Provide SLOWRUN_FINEWEB_CACHE as either a
# local path or URL to fineweb_data.tar.gz.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

RUN_NAME="${SLOWRUN_RUN_NAME:-baseline-1-H100}"
NPROC="${SLOWRUN_NPROC:-1}"
VENV_DIR="${SLOWRUN_VENV:-.venv}"
CACHE_DIR="${SLOWRUN_CACHE_DIR:-.slowrun-cache}"
DATA_DIR="${SLOWRUN_DATA_DIR:-fineweb_data}"
FINEWEB_CACHE="${SLOWRUN_FINEWEB_CACHE:-}"
WHEELHOUSE_CACHE="${SLOWRUN_WHEELHOUSE_CACHE:-}"
WHEELHOUSE_DIR="$CACHE_DIR/wheelhouse"
SKIP_APT_PREFLIGHT="${SLOWRUN_SKIP_APT_PREFLIGHT:-0}"
DEFAULT_TRAIN_ARGS=(--n_layer 16 --n_embd 288 --n_head 6 --max-train-steps 2825)
if (( "$#" > 0 )); then
  TRAIN_ARGS=("$@")
else
  TRAIN_ARGS=("${DEFAULT_TRAIN_ARGS[@]}")
fi

mkdir -p "$CACHE_DIR"

preflight_system_deps() {
  local missing=()
  command -v gcc >/dev/null 2>&1 || missing+=(gcc)
  command -v g++ >/dev/null 2>&1 || missing+=(g++)
  if ! python3 - <<'PY' >/dev/null 2>&1
import sysconfig
from pathlib import Path
header = Path(sysconfig.get_paths()["include"]) / "Python.h"
raise SystemExit(0 if header.exists() else 1)
PY
  then
    missing+=(python3-dev)
  fi

  if (( ${#missing[@]} > 0 )); then
    cat >&2 <<EOF
Missing system dependencies needed by torch.compile/Triton: ${missing[*]}

Install them before starting a paid run, for example:
  sudo apt-get update
  sudo apt-get install -y python3.12-dev gcc g++

Set SLOWRUN_SKIP_APT_PREFLIGHT=1 only if the image uses different package names
but Python.h and compilers are available through another path.
EOF
    exit 3
  fi
}

if [[ "$SKIP_APT_PREFLIGHT" != "1" ]]; then
  preflight_system_deps
fi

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

echo "Launching Tiny run:"
echo "  run_name=$RUN_NAME"
echo "  nproc=$NPROC"
echo "  train_args=${TRAIN_ARGS[*]}"

torchrun --standalone --nproc_per_node="$NPROC" tiny/train.py \
  --run-name "$RUN_NAME" \
  --input_bin "$DATA_DIR/fineweb_train.pt" \
  --input_val_bin "$DATA_DIR/fineweb_val.pt" \
  --output_json "runs/$RUN_NAME/result.json" \
  "${TRAIN_ARGS[@]}"
