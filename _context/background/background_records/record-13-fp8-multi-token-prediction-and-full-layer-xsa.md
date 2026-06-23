# Record 13 — FP8 multi-token prediction and full-layer XSA

Part of: [background records index](INDEX.md)

| Field | Value |
|---|---|
| Validation loss | 3.315 |
| Delta vs prior | −0.009 |
| Cumulative gain | −0.113 |
| Reported time | 13.9m |
| Date | 06-08 |
| Leaderboard description | FP8 MTP + full-layer XSA branch |

## Archived Section 5.12 Record 13 — FP8 multi-token prediction and full-layer XSA

**Loss:** 3.315 on the leaderboard  
**Submitted checkpoint-average loss:** 3.316223  
**Reported time:** 13.9 minutes on the leaderboard; 13.78 minutes in the PR  
**PR:** [#93](https://github.com/qlabs-eng/slowrun/pull/93)  
**Commit:** [`9732ac2`](https://github.com/qlabs-eng/slowrun/commit/9732ac294aba594a1fbb3aff1bb93cfdf2ce6788)

### Branch warning

This recipe builds on the XSA branch and does **not** include recurrence. It uses 16 epochs, final WD 1.25, and a 60% LR warmdown.

### A. Multi-token prediction with one LM head

There are no separate future-token heads. One LM head produces a distribution for each position, and that distribution is scored against several shifted targets.

With three predictions, a hidden state at token position \(t\) is trained against:

- ordinary next token \(x_{t+1}\), weight 1.0;
- token \(x_{t+2}\), initial weight 0.5;
- token \(x_{t+3}\), initial weight 0.25.

The per-position objective is:

\[
L_t=L(z_t,x_{t+1})+w_1(t)L(z_t,x_{t+2})+w_2(t)L(z_t,x_{t+3})
\]

The terms are summed rather than normalized by their total weight.

### Staggered annealing

The extra targets vanish during the first 66% of training:

- the furthest target, \(x_{t+3}\), linearly decays from 0.25 to zero over 0–33% progress;
- the middle target, \(x_{t+2}\), remains at 0.5 until 33%, then linearly decays to zero by 66%;
- ordinary next-token weight remains 1.0 throughout.

After 66%, training is standard next-token prediction.

The weight vector retains fixed shape so `torch.compile` and the custom kernel do not need a new graph when an auxiliary weight reaches zero.

### B. Custom FP8 output-loss path

The transformer trunk remains BF16. FP8 is used around the large vocabulary projection and its training loss.

Key implementation details:

- the LM-head weight is stored in `(hidden, vocabulary)` layout;
- activations and weights are converted to FP8 E4M3 with fixed scales;
- `torch._scaled_mm` performs the vocabulary projection;
- a hand-written CUDA kernel applies softcap, cross-entropy, MTP target handling, and creates an FP8 E5M2 logit gradient;
- a tiled Triton transpose-copy supports the weight-gradient path;
- the padded vocabulary is compile-time fixed at 50,304;
- the CUDA kernel targets compute capability 9.0 and is compiled at import time.

The default scales are:

```text
activation scale = 100 / 448
weight scale     = 1.6 / 448
gradient scale   = 0.75 / 448
```

The import-time compile is why each DDP process must call `torch.cuda.set_device(LOCAL_RANK)` before importing `cuda_kernels.py`.

### C. XSA extended to all layers

`xsa_mode` changes from `first6` to `all`, enabling learned XSA in all sixteen transformer blocks.

### Validation remains conventional

The PR explicitly validates with the BF16 LM-head path, logit softcap, and ordinary `F.cross_entropy` on only the true next-token target. FP8 and MTP affect training, not the reported validation metric.

### Systems effect

The PR reports:

- 3.316223 checkpoint-averaged loss;
- 13.78 minutes training time;
- 16.59 minutes wall time;
- approximately 63,426 MiB peak GPU memory.

The output-loss optimization creates enough time margin to add richer training computation while staying under the 15-minute convention.

### Flattened-offset detail

The source implements future targets as offsets in the flattened target array. It does not add a separate MTP boundary mask at the end of each packed row. This is an implementation detail to remember when modifying or independently reproducing the kernel.

---
