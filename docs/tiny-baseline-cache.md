# Tiny Baseline Cache

The Tiny track baseline should not spend 8xH100 time on package downloads or
FineWeb preprocessing. Treat the GPU lease as training-only.

## What Is Cached

- `wheelhouse.tar.gz`: wheels for `requirements.txt`, so the GPU machine can
  install dependencies without redownloading multi-GB packages.
- `fineweb_data.tar.gz`: deterministic pre-tokenized FineWeb tensors:
  - `fineweb_data/fineweb_train.pt`
  - `fineweb_data/fineweb_val.pt`
- `manifest.json`: archive hashes and the git commit used to build the cache.

The data cache is validated against the hashes embedded in `prepare_data.py`.
When the cache is built with a different PyTorch version, the serialized `.pt`
file hash can differ even when tensor content is identical. The verifier accepts
the challenge file hashes or the stable tensor-content hashes.

## Build The Cache Once

Run this on a cheap persistent Linux machine, not on an 8xH100 lease:

```bash
SLOWRUN_CACHE_OUT=baseline_cache ./scripts/build_tiny_cache.sh
```

The first baseline run showed that a cross-built wheelhouse can miss transitive
Torch CUDA packages such as `cuda-bindings`, `nvidia-*`, and `triton`. For a
fully offline install, build the wheelhouse natively on Linux with the same
Python minor version as the GPU host. The script verifies this by installing
`requirements.txt` from the wheelhouse into a temporary venv.

If HuggingFace rate limits the FineWeb stream, set `HF_TOKEN` in the shell before
running the command. Do not print or commit the token.

Upload these outputs to persistent storage, or attach them to the Flywheel
baseline node as artifacts:

```text
baseline_cache/fineweb_data.tar.gz
baseline_cache/wheelhouse.tar.gz
baseline_cache/manifest.json
```

Flywheel artifact uploads currently expose a 10 MB per-file limit. The data and
wheelhouse archives are larger than that, so use another persistent store for
direct remote downloads, or copy the local cache to a newly rented host with:

```bash
SLOWRUN_SSH_KEY=/path/to/key ./scripts/sync_tiny_cache_to_host.sh ubuntu@host
```

## Run On 8xH100

On the rented GPU machine:

```bash
export SLOWRUN_FINEWEB_CACHE="https://.../fineweb_data.tar.gz"
export SLOWRUN_WHEELHOUSE_CACHE="https://.../wheelhouse.tar.gz"
export SLOWRUN_RUN_NAME="baseline-reproduction"
export SLOWRUN_NPROC=8

./scripts/run_tiny_cached.sh \
  --n_layer 16 \
  --n_embd 1024 \
  --n_head 8
```

## Run The 1-H100 Proxy Baseline

The 1-H100 proxy keeps the Tiny last-record implementation and dataset but
shrinks width to target roughly one eighth of the baseline training FLOPs/token:

```bash
export SLOWRUN_FINEWEB_CACHE="https://.../fineweb_data.tar.gz"
export SLOWRUN_WHEELHOUSE_CACHE="https://.../wheelhouse.tar.gz"
export SLOWRUN_RUN_NAME="baseline-1-H100"
export SLOWRUN_NPROC=1

./scripts/run_tiny_cached.sh
```

The runner uses `torchrun` even for one GPU because the optimizer expects the
distributed process group to exist. Extra arguments passed to
`run_tiny_cached.sh` are forwarded to `tiny/train.py`. On this branch the
default runner settings are the 1-H100 proxy: `SLOWRUN_NPROC=1`,
`--n_layer 16 --n_embd 288 --n_head 6 --max-train-steps 2825`.

The FLOPs smoke check for this config is committed at
`runs/baseline-1-H100/flops-smoke.json`. It matches the original Tiny baseline
parameter/FLOPs accounting and shows that `288/6` is `1.0087x` the exact
one-eighth FLOPs/token target. Using `2825` steps instead of the observed
baseline `2850` steps makes total scheduled training FLOPs match one eighth of
the full baseline more closely.

The launcher disables WANDB and unsets `WANDB_API_KEY`. It refuses to call
`prepare_data.py` when `fineweb_data/` is missing or invalid, because that would
waste GPU lease time.

It also checks for `gcc`, `g++`, and `Python.h` before installing Python
packages. The previous run failed once during Triton/Inductor setup because
`python3.12-dev` was missing. Install this on the image before paid training:

```bash
sudo apt-get update
sudo apt-get install -y python3.12-dev gcc g++
```

Expected paid setup time with both caches present should be roughly the archive
download and extraction time. The actual Tiny baseline training remains about
14-16 minutes on a compatible 8xH100 node.
