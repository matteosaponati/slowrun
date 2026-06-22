# Slowrun Tiny Last-Record Baseline Reproduction

Run date: 2026-06-22
Flywheel node: `31f7fb27-4f24-5bdd-bb93-11aad1d98bd6`
Flywheel node slug: `polished-unit-2648`
Flywheel execution: `4d15b626-fdda-45c6-a6c7-5a262cd0173a`
Branch: `baseline-reproduction`

## Outcome

The Tiny last-record baseline completed successfully on 8xH100.

- Best validation loss: `3.3101790578741777`
- Minimum validation BPB: `1.075679`
- Final EMA validation loss: `3.3279834546540914`
- Total wall time: `1191.19s` / `19.85m`
- Training time reported by script: `14.09m`
- Peak memory: `63842.70 MiB`
- Result file: `runs/baseline-reproduction/result.json`

The result is close to the README record target of validation loss `3.307` and time `14.1 mins`. The reported training time matches the baseline time; total wall time is longer because it includes setup, validation, checkpoint/model save, and wrapper overhead.

## Compute

- Provider: Nebius through Flywheel managed compute
- Offer: `nebius::computeplatform-e00rd6tq14adjee1xw::8gpu-128vcpu-1600gb`
- Hostname observed: `computeinstance-e00xmr1g9x50xxvctt`
- GPUs: 8x NVIDIA H100 80GB HBM3
- Lease id: `9a02f03c-d636-4eba-aef9-52a02aea6423`
- Grant id: `fdd75d03-864b-4316-953a-a35f235536b8`
- Charged: `2172` cents
- Lease state after run: released / instance terminated

## Data and Cache

The run used the local cache tarballs copied to the compute host, not uploaded to Flywheel:

- `/home/ubuntu/slowrun-cache/fineweb_data.tar.gz`
- `/home/ubuntu/slowrun-cache/wheelhouse.tar.gz`

Cache hashes are recorded in `cache-sha256.txt`.

Dataset tensor content verification passed before the final run:

- Validation tensor content hash: `bbea0a14183f3dbc7ed78ebe5debeb322eef1cb6aa3696d036c4dd176f27dd01`
- Training tensor content hash: `81a8c9ae584e8967534334d4a579072e3bee8e0cbb3a717aab7702ff900536b5`

The file-byte hashes differ from canonical examples because local Torch serialization can differ, but tensor content matched.

## Auth and Logging

- W&B API key used: no
- `WANDB_MODE=disabled`
- `WANDB_DISABLED=true`
- Result `wandb_url`: `null`
- HuggingFace token injected: no

The final run completed without injecting the HuggingFace token. Some setup warnings referenced HuggingFace unauthenticated access, but they did not block the baseline.

## Large Artifacts

The final run produced these large remote checkpoint/model files:

- `runs/baseline-reproduction/model.pt`, size `1267780763` bytes, sha256 `e50d3e2a8229c8f8d4b26900439c4a229c58265ce0fc2889ed17b2d44de6575f`
- `runs/baseline-reproduction/checkpoints/epoch_012.pt`, size `1267790923` bytes, sha256 `17b129b26649d099ca71ef7d16d8e503bd52d71b2103b972555c2e671bceeaab`
- `runs/baseline-reproduction/checkpoints/epoch_013.pt`, size `1267790923` bytes, sha256 `4e10eba29c48427638617317d835cb4f1fbf669cf3689e8681536bc59e1a944f`
- `runs/baseline-reproduction/checkpoints/epoch_014.pt`, size `1267790923` bytes, sha256 `2e0c9700cb3abc23927aad317c858402fe00ebe702acf46063c757184ae06831`
- `runs/baseline-reproduction/checkpoints/epoch_015.pt`, size `1267790923` bytes, sha256 `b4f524080683a6f93d390727976c4ecba1f1e86482bae58ff7b43d598aa667ad`

These large files were not uploaded to Flywheel. They also were not copied locally before the lease was released. After release, the host timed out over SSH and Flywheel reported the instance terminated, so these checkpoint binaries are not recoverable from this run.

## Copied Local Artifacts

Local compact artifact bundle:

`/Users/matteosaponati/Desktop/repos/slowrun/runs/baseline-reproduction/remote-artifacts/`

Copied files:

- `result.json`
- `train-final.log`
- `terminal.log`
- `train-rerun.log`
- `train.log`
- `train.py`
- `pip-freeze.txt`
- `pip-fill-after-local-top-level.log`
- `pip-online-fill.log`
- `apt-python-dev.log`
- `environment.txt`
- `nvidia-smi.txt`
- `run-files-sha256.txt`
- `cache-sha256.txt`
- `run-report.md`

## Setup Issues Encountered

1. Offline wheelhouse install was incomplete. The cached wheelhouse did not include all transitive CUDA/Torch dependencies, beginning with `cuda-bindings==12.9.4`.
2. Live fix used during run: install cached top-level wheels with `--no-deps`, then let pip fill missing dependencies from the index.
3. Triton/Inductor compile failed once because the host lacked Python headers: `fatal error: Python.h: No such file or directory`.
4. Live fix used during run: `sudo apt-get install -y python3.12-dev`.

The cache-building scripts should be updated before the next paid run so the setup is fully warm and does not require online dependency fill or apt repair.
