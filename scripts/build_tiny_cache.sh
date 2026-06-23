#!/usr/bin/env bash
set -euo pipefail

# Build reusable Tiny-track cache artifacts:
#   1. wheelhouse.tar.gz: Linux Python wheels for offline install on rented GPUs.
#   2. fineweb_data.tar.gz: deterministic pre-tokenized FineWeb tensors.
#
# This should be run on a cheap persistent machine, not on an 8xH100 lease.
# If the FineWeb download needs auth, set HF_TOKEN in the environment.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

CACHE_OUT="${SLOWRUN_CACHE_OUT:-baseline_cache}"
VENV_DIR="${SLOWRUN_VENV:-.venv-cache-build}"
WHEELHOUSE_DIR="$CACHE_OUT/wheelhouse"
DATA_DIR="${SLOWRUN_DATA_DIR:-fineweb_data}"
PYTHON_BIN="${PYTHON:-python3}"
WHEEL_PLATFORMS="${SLOWRUN_WHEEL_PLATFORMS:-manylinux_2_28_x86_64 manylinux_2_27_x86_64 manylinux2014_x86_64 manylinux_2_17_x86_64}"
WHEEL_PYTHON_VERSION="${SLOWRUN_WHEEL_PYTHON_VERSION:-312}"
WHEEL_ABI="${SLOWRUN_WHEEL_ABI:-cp312}"
BUILD_WHEELHOUSE_MODE="${SLOWRUN_BUILD_WHEELHOUSE_MODE:-auto}"
export CACHE_OUT

mkdir -p "$CACHE_OUT" "$WHEELHOUSE_DIR"

"$PYTHON_BIN" -m venv "$VENV_DIR"
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

python -m pip install --upgrade pip

build_for_linux_target=false
if [[ "$BUILD_WHEELHOUSE_MODE" == "native" ]]; then
  build_for_linux_target=false
elif [[ "$BUILD_WHEELHOUSE_MODE" == "cross" ]]; then
  build_for_linux_target=true
elif [[ "$(uname -s)" != "Linux" ]]; then
  build_for_linux_target=true
fi

if [[ "$build_for_linux_target" == "true" ]]; then
  echo "Building cross-platform wheelhouse for Linux cp${WHEEL_PYTHON_VERSION}."
  echo "For a complete torch CUDA wheelhouse, prefer running this script on Linux."
  platform_args=()
  for platform in $WHEEL_PLATFORMS; do
    platform_args+=(--platform "$platform")
  done

  python -m pip download \
    --only-binary=:all: \
    --implementation cp \
    "${platform_args[@]}" \
    --python-version "$WHEEL_PYTHON_VERSION" \
    --abi "$WHEEL_ABI" \
    -r requirements.txt \
    -d "$WHEELHOUSE_DIR"
else
  echo "Building native Linux wheelhouse with full transitive dependencies."
  python -m pip download \
    --only-binary=:all: \
    -r requirements.txt \
    -d "$WHEELHOUSE_DIR"

  tmp_venv="$CACHE_OUT/.wheelhouse-test-venv"
  rm -rf "$tmp_venv"
  "$PYTHON_BIN" -m venv "$tmp_venv"
  "$tmp_venv/bin/python" -m pip install --no-index --find-links "$WHEELHOUSE_DIR" -r requirements.txt
  "$tmp_venv/bin/python" - <<'PY'
import torch
print("verified torch", torch.__version__)
PY
  rm -rf "$tmp_venv"
fi

# Install local-platform deps only for prepare_data.py. The wheelhouse above is
# intentionally Linux-targeted and may not be installable on this builder.
python -m pip install torch tiktoken numpy datasets tqdm

if ! python scripts/verify_fineweb_data.py "$DATA_DIR"; then
  echo "fineweb cache missing or invalid; generating $DATA_DIR"
  set +e
  python prepare_data.py --local_dir "$DATA_DIR"
  prepare_status=$?
  set -e
  if [[ "$prepare_status" -ne 0 ]]; then
    echo "prepare_data.py exited non-zero; checking whether deterministic tensor content was still written"
  fi
  python scripts/verify_fineweb_data.py "$DATA_DIR"
fi

tar -C "$CACHE_OUT" -czf "$CACHE_OUT/wheelhouse.tar.gz" wheelhouse
tar -czf "$CACHE_OUT/fineweb_data.tar.gz" "$DATA_DIR"

python - <<'PY'
import hashlib
import json
import os
import subprocess
from pathlib import Path

root = Path.cwd()
cache = Path(os.environ["CACHE_OUT"])

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

try:
    git_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True
    ).strip()
except Exception:
    git_commit = None

manifest = {
    "git_commit": git_commit,
    "track": "tiny",
    "created_by": "scripts/build_tiny_cache.sh",
    "wheel_target": {
        "mode": os.environ.get("SLOWRUN_BUILD_WHEELHOUSE_MODE", "auto"),
        "platforms": os.environ.get(
            "SLOWRUN_WHEEL_PLATFORMS",
            "manylinux_2_28_x86_64 manylinux_2_27_x86_64 manylinux2014_x86_64 manylinux_2_17_x86_64",
        ).split(),
        "python_version": os.environ.get("SLOWRUN_WHEEL_PYTHON_VERSION", "312"),
        "abi": os.environ.get("SLOWRUN_WHEEL_ABI", "cp312"),
    },
    "archives": {
        "fineweb_data.tar.gz": sha256(cache / "fineweb_data.tar.gz"),
        "wheelhouse.tar.gz": sha256(cache / "wheelhouse.tar.gz"),
    },
}

(cache / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps(manifest, indent=2))
PY

echo
echo "Cache artifacts ready under $CACHE_OUT/"
echo "Upload these to persistent storage or attach them to the Flywheel baseline node:"
echo "  $CACHE_OUT/fineweb_data.tar.gz"
echo "  $CACHE_OUT/wheelhouse.tar.gz"
echo "  $CACHE_OUT/manifest.json"
