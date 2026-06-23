# Record 6 — Half-truncated RoPE, partial key offset, and residual λ initialization

Part of: [background records index](INDEX.md)

| Field | Value |
|---|---|
| Validation loss | 3.374 |
| Delta vs prior | −0.009 |
| Cumulative gain | −0.054 |
| Reported time | 14.8m |
| Date | 03-06 |
| Leaderboard description | Half-truncated RoPE, partial key offset, residual λ=1.1 |

## Archived Section 5.5 Record 6 — Half-truncated RoPE, partial key offset, and residual λ initialization

**Loss:** 3.374  
**Leaderboard improvement:** −0.009  
**PR:** [#29](https://github.com/qlabs-eng/slowrun/pull/29)  
**Commit:** [`ed62160`](https://github.com/qlabs-eng/slowrun/commit/ed62160275273197c3a996c4469d735a05c5eedb)

This entry is a **three-change bundle**. The submitter explicitly noted that the changes interacted and were not independently additive.

### A. Half-truncated RoPE

The head dimension is 128. Standard RoPE would provide 64 rotation frequencies. The new code computes normal frequencies for the first 32 pairs and sets the remaining 32 frequencies to zero.

For zero frequency:

\[
\cos(0)=1,\qquad \sin(0)=0
\]

so half of the rotary pairs are unchanged by position. The head therefore contains:

- a position-sensitive subspace;
- a position-invariant subspace.

This lets attention combine relative-position matching with content matching that does not rotate as token distance changes.

### B. Partial key offset

On full-window layers—layers matching `L` in the `SSSL` pattern, plus the final layer—the implementation shifts the second half of the key channels by one position:

```python
k[:, 1:, :, head_dim // 2:] = k[:, :-1, :, head_dim // 2:]
```

The intended motivation is to make an induction-like operation easier: a query can match a previous pattern while retrieving channels associated with the preceding position’s key representation.

The safest implementation-level description is “shift the second half of K channels.” The code comment calls these stationary dimensions, but the exact rotary layout means the shifted half is not a perfect one-to-one selection of every zero-frequency channel.

### C. Residual multipliers initialized to 1.1

The learned residual coefficients are initialized as:

\[
\lambda_i=1.1
\]

instead of 1.0. The input-reinjection coefficients remain 0.1.

Since this multiplication occurs before every block, it changes how representations from different depths are weighted through the trunk and initially gives later transformations greater relative influence.

### Why the bundle can help

The three changes jointly alter:

- how position is represented;
- how local sequence transitions can be retrieved;
- how information is weighted across depth.

The PR reports that individual combinations behaved differently, so the 0.009 leaderboard gain should be assigned to the bundle rather than to any one component.

---
