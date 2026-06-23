# Record 11 — Learnable Exclusive Self-Attention in the first six layers

Part of: [background records index](INDEX.md)

| Field | Value |
|---|---|
| Validation loss | 3.329 |
| Delta vs prior | −0.003 |
| Cumulative gain | −0.099 |
| Reported time | 14.7m |
| Date | 06-07 |
| Leaderboard description | Learnable XSA in first six layers |

## Archived Section 5.10 Record 11 — Learnable Exclusive Self-Attention in the first six layers

**Loss:** 3.329  
**Leaderboard improvement:** −0.003  
**PR:** [#91](https://github.com/qlabs-eng/slowrun/pull/91)  
**Commit:** [`bcf188f`](https://github.com/qlabs-eng/slowrun/commit/bcf188f2912479ad76e17b6589d69bed882fe525)

### What XSA does

Let \(y_{t,h}\) be the output of attention head \(h\), and let \(v_{t,h}\) be the current token’s value vector. Define:

\[
\hat v_{t,h}=\frac{v_{t,h}}{\max(\lVert v_{t,h}\rVert,\epsilon)}
\]

The implementation subtracts a learned fraction of the component of \(y\) parallel to the current value:

\[
y'_{t,h}=y_{t,h}-\tanh(\alpha_{i,h})
\langle y_{t,h},\hat v_{t,h}\rangle\hat v_{t,h}
\]

There is one \(\alpha\) per layer and attention head.

### Initialization and placement

- `xsa_alphas` has shape `[16, 8]`.
- It is initialized to zero, so `tanh(alpha)=0` and XSA begins as an exact no-op.
- In this submission, XSA is active only in layers 0–5.
- It is applied after attention retrieval and before the existing sigmoid per-head gate.

### Optimization

XSA scalars use AdamW with:

- scalar learning rate;
- betas `(0.9, 0.95)`;
- no weight decay.

### Intended effect

An attention head should retrieve useful context, not merely return a representation aligned with the current token’s own value. XSA explicitly suppresses a learnable amount of that self-aligned component.

### Source of the 3.329 score

The PR reports:

- raw final validation loss: 3.393009;
- EMA validation loss: 3.346719;
- checkpoint-averaged validation loss: **3.329040**.

Thus, the record came from the complete training-and-averaging pipeline rather than the raw final checkpoint.

---
