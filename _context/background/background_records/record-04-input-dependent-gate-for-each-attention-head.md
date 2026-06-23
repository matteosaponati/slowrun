# Record 4 — Input-dependent gate for each attention head

Part of: [background records index](INDEX.md)

| Field | Value |
|---|---|
| Validation loss | 3.385 |
| Delta vs prior | −0.010 |
| Cumulative gain | −0.043 |
| Reported time | 14.6m |
| Date | 03-04 |
| Leaderboard description | Per-head attention gating |

## Archived Section 5.3 Record 4 — Input-dependent gate for each attention head

**Loss:** 3.385  
**Leaderboard improvement:** −0.010  
**PR:** [#23](https://github.com/qlabs-eng/slowrun/pull/23)  
**Commit:** [`781d005`](https://github.com/qlabs-eng/slowrun/commit/781d005e8e99a8af0ee9ab356a4c543778730f6b)

### What changed

Every attention layer receives a tiny bias-free linear gate from the first 12 channels of its normalized input to one scalar per attention head:

\[
g_{t,h}=\sigma\left(W^{gate}_h x_{t,:12}\right)
\]

The attention output of head \(h\) becomes:

\[
y_{t,h}\leftarrow g_{t,h}y_{t,h}
\]

### Initialization

The gate matrices are zero-initialized, so all gates begin at:

\[
\sigma(0)=0.5
\]

This is not an identity initialization. At initialization it halves each head’s attention output, while still allowing gradients to learn token- and head-specific suppression or amplification.

### Parameter and optimizer details

Each layer adds only:

\[
12\times 8=96
\]

parameters, or 1,536 parameters over all sixteen layers.

These small matrices are excluded from Muon and use AdamW with:

- the scalar learning rate;
- betas `(0.9, 0.99)`;
- zero weight decay.

### Why it can help

A head is no longer forced to contribute for every token. The network can learn conditional no-op behavior and reduce harmful or redundant head outputs without requiring the attention distribution itself to become degenerate.

---
