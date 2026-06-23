# Record 5 — Earlier learning-rate warmdown

Part of: [background records index](INDEX.md)

| Field | Value |
|---|---|
| Validation loss | 3.383 |
| Delta vs prior | −0.002 |
| Cumulative gain | −0.045 |
| Reported time | 14.6m |
| Date | 03-06 |
| Leaderboard description | Warmdown-ratio update |

## Archived Section 5.4 Record 5 — Earlier learning-rate warmdown

**Loss:** 3.383  
**Leaderboard improvement:** −0.002  
**PR:** [#28](https://github.com/qlabs-eng/slowrun/pull/28)  
**Commit:** [`56559aa`](https://github.com/qlabs-eng/slowrun/commit/56559aa8526708c107e1e28eb8fc4a1721bd9c67)

### Historical change

The `warmdown_ratio` default changed from **0.5 to 0.6**.

The scheduler has no warmup and holds the LR at its peak until the warmdown phase begins. A ratio of 0.6 means that decay occupies the final 60% of training, so decay starts at approximately 40% progress rather than 50%.

For total step count \(N\):

\[
m(t)=
\begin{cases}
1, & t\leq 0.4N \\
\frac{N-t}{0.6N}, & t>0.4N
\end{cases}
\]

All optimizer-group learning rates are multiplied by \(m(t)\).

### Why it can help

In this repeated-data regime, a long high-LR phase may continue moving among solutions after the useful large-step learning period. Beginning decay earlier gives the optimizer more time to settle into a lower-loss basin.

### Final-version difference

The current 3.307 script uses `warmdown_ratio=0.4`, so its main LR decay starts at 60% progress. The 0.6 value is the historical setting that established this record, not the final value.

---
