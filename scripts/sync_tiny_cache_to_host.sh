#!/usr/bin/env bash
set -euo pipefail

# Copy the prepared Tiny baseline cache to a rented GPU host.
#
# Usage:
#   SLOWRUN_SSH_KEY=/path/to/key SLOWRUN_SSH_PORT=22 \
#     ./scripts/sync_tiny_cache_to_host.sh ubuntu@1.2.3.4
#
# After syncing, run scripts/run_tiny_cached.sh on the remote host with:
#   SLOWRUN_FINEWEB_CACHE=<remote-cache-dir>/fineweb_data.tar.gz
#   SLOWRUN_WHEELHOUSE_CACHE=<remote-cache-dir>/wheelhouse.tar.gz

if [[ "$#" -ne 1 ]]; then
  echo "usage: $0 user@host" >&2
  exit 2
fi

REMOTE="$1"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

CACHE_OUT="${SLOWRUN_CACHE_OUT:-baseline_cache}"
REMOTE_CACHE_DIR="${SLOWRUN_REMOTE_CACHE_DIR:-/home/ubuntu/slowrun-cache}"
SSH_PORT="${SLOWRUN_SSH_PORT:-22}"
SSH_KEY="${SLOWRUN_SSH_KEY:-}"

ssh_args=(-p "$SSH_PORT" -o StrictHostKeyChecking=accept-new)
scp_args=(-P "$SSH_PORT" -o StrictHostKeyChecking=accept-new)
if [[ -n "$SSH_KEY" ]]; then
  ssh_args=(-i "$SSH_KEY" "${ssh_args[@]}")
  scp_args=(-i "$SSH_KEY" "${scp_args[@]}")
fi

for file in fineweb_data.tar.gz wheelhouse.tar.gz manifest.json; do
  if [[ ! -f "$CACHE_OUT/$file" ]]; then
    echo "missing cache file: $CACHE_OUT/$file" >&2
    exit 1
  fi
done

ssh "${ssh_args[@]}" "$REMOTE" "mkdir -p '$REMOTE_CACHE_DIR'"
scp "${scp_args[@]}" \
  "$CACHE_OUT/fineweb_data.tar.gz" \
  "$CACHE_OUT/wheelhouse.tar.gz" \
  "$CACHE_OUT/manifest.json" \
  "$REMOTE:$REMOTE_CACHE_DIR/"

cat <<EOF
Cache synced to $REMOTE:$REMOTE_CACHE_DIR

On the remote host, use:
  export SLOWRUN_FINEWEB_CACHE="$REMOTE_CACHE_DIR/fineweb_data.tar.gz"
  export SLOWRUN_WHEELHOUSE_CACHE="$REMOTE_CACHE_DIR/wheelhouse.tar.gz"
  export SLOWRUN_RUN_NAME="baseline-reproduction"
  ./scripts/run_tiny_cached.sh
EOF
