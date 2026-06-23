# Record 12 — Late two-pass, weight-shared recurrence

Part of: [background records index](INDEX.md)

| Field | Value |
|---|---|
| Validation loss | 3.324 |
| Delta vs prior | −0.005 |
| Cumulative gain | −0.104 |
| Reported time | 14.9m |
| Date | 06-07 |
| Leaderboard description | Late 2× recurrence branch |

## Archived Section 5.11 Record 12 — Late two-pass, weight-shared recurrence

**Loss:** 3.324  
**Leaderboard improvement:** −0.005  
**PR:** [#92](https://github.com/qlabs-eng/slowrun/pull/92)  
**Commit:** [`a2c443e`](https://github.com/qlabs-eng/slowrun/commit/a2c443e18f99d0f6e35c6013c752e636fe402213)

### Branch warning

This record is not simply the 3.329 XSA script plus recurrence. Its default recipe sets XSA to `off`, changes to 15 epochs, uses final weight decay 0.93, and changes the warmdown fraction to 0.4.

### Core recurrence

Let \(F_\theta\) denote the complete 16-layer trunk. Early in training:

\[
h=F_\theta(x)
\]

During the final 30%:

\[
h^{(1)}=F_\theta(x)
\]

\[
h^{(2)}=F_\theta(\operatorname{stopgrad}(h^{(1)}))
\]

The same parameters \(\theta\) are reused, so the parameter count barely changes while the effective depth becomes 32 layers.

### Truncated backpropagation

The first pass runs under `torch.no_grad()` and its output is detached. Only the last recurrent pass receives gradients. This is BPTT length 1.

Consequences:

- two forward passes are paid in the late phase;
- only one full backward graph is stored;
- memory and backward cost remain much lower than ordinary 32-layer training.

### Original-embedding reinjection

At the beginning, the normalized token embedding is stored as `x_emb`. In every recurrent pass:

- each block’s `x0` reinjection uses this original embedding;
- value-embedding projections also use this original embedding;
- they do not use the drifting recurrent hidden state as their anchor.

This provides a stable token-identity reference during iterative refinement.

### Schedule

- first 70%: one trunk pass;
- final 30%: two trunk passes;
- average trunk executions per training example: \(0.7(1)+0.3(2)=1.3\);
- average effective block applications: \(16\times1.3=20.8\).

Final validation, EMA evaluation, and checkpoint-average evaluation use two passes.

### Result

The PR reported 3.324946 minimum validation loss in 14.99 minutes of training time.

---
