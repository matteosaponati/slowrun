# Record 7 — Three-phase weight-decay schedule

Part of: [background records index](INDEX.md)

| Field | Value |
|---|---|
| Validation loss | 3.365 |
| Delta vs prior | −0.009 |
| Cumulative gain | −0.063 |
| Reported time | 14.8m |
| Date | 03-15 |
| Leaderboard description | Weight-decay schedule |

## Archived Section 5.6 Record 7 — Three-phase weight-decay schedule

**Loss:** 3.365  
**Leaderboard improvement:** −0.009  
**PR:** [#38](https://github.com/qlabs-eng/slowrun/pull/38)  
**Commit:** [`42c3912`](https://github.com/qlabs-eng/slowrun/commit/42c39127d19bebbb806afd630fa852936da35562)

### Motivation

The submission observed strong late overfitting: training loss continued decreasing while validation loss stopped improving or worsened. Constant regularization was replaced with phase-dependent regularization.

### Historical schedule

For the original 16-epoch recipe:

1. **Early phase:** hold weight decay at 0.8 through epoch 2.
2. **Middle phase:** linearly reduce it from 0.8 to 0.1 between epochs 2 and 8.
3. **Late phase:** linearly increase it from 0.1 to 1.25 between epoch 8 and the end.

Formally, with epoch-equivalent progress \(e\):

\[
WD(e)=
\begin{cases}
0.8, & 0\leq e\leq2 \\
0.8+(0.1-0.8)\frac{e-2}{6}, & 2<e\leq8 \\
0.1+(1.25-0.1)\frac{e-8}{8}, & 8<e\leq16
\end{cases}
\]

The schedule scales only parameter groups whose initial weight decay is nonzero. Scalar and gate groups remain at zero decay.

### Interpretation

- Strong early decay controls a highly overparameterized model.
- Lower middle decay permits more aggressive fitting once useful representations have formed.
- Rising late decay counteracts memorization during repeated passes over the same data.

### Final-version difference

The final recipe retains the same hold/decay/ramp structure but uses 15 epochs and an end value of **0.93**, not 1.25.

---
