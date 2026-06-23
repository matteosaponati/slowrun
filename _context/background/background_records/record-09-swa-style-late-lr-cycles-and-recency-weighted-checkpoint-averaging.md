# Record 9 — SWA-style late LR cycles and recency-weighted checkpoint averaging

Part of: [background records index](INDEX.md)

| Field | Value |
|---|---|
| Validation loss | 3.345 |
| Delta vs prior | −0.008 |
| Cumulative gain | −0.083 |
| Reported time | 14.6m |
| Date | 04-01 |
| Leaderboard description | SWA and checkpoint averaging |

## Archived Section 5.8 Record 9 — SWA-style late LR cycles and recency-weighted checkpoint averaging

**Loss:** 3.345  
**Leaderboard improvement:** −0.008  
**PR:** [#57](https://github.com/qlabs-eng/slowrun/pull/57)  
**Commit:** [`e094217`](https://github.com/qlabs-eng/slowrun/commit/e094217e7a1abffae5b3ee06737b6d1747d76a48)

### What changed

This entry combines several changes:

1. cosine LR cycling during the final four epochs;
2. saving the final four epoch checkpoints;
3. recency-weighted parameter averaging of those checkpoints;
4. scaling all base learning rates by 0.8;
5. increasing per-GPU microbatch size from 16 to 32 while preserving the global 524,288-token batch.

The larger microbatch changes gradient accumulation from two microsteps to one on 8×H100:

\[
32\times2048\times8=524{,}288\text{ tokens}
\]

### Late cyclic schedule

Once the final-four-epoch region begins, each epoch runs a cosine cycle. At the start of a cycle, the multiplier is near the current main-schedule multiplier; by the end it approaches 0.05:

\[
m_{cycle}(u)=0.05+(m_{base}-0.05)\frac{1+\cos(\pi u)}{2}
\]

for normalized within-epoch progress \(u\in[0,1]\).

The purpose is to create several related but nonidentical late solutions.

### Checkpoint averaging

For four saved checkpoints \(\theta_1,\dots,\theta_4\), the final merged parameter is:

\[
\theta_{avg}=0.1\theta_1+0.2\theta_2+0.3\theta_3+0.4\theta_4
\]

This is parameter-space averaging, not a four-model inference ensemble.

### Difference from EMA

- EMA continuously averages steps across training.
- Checkpoint averaging combines a deliberately diversified set of late epoch endpoints.
- Both produce one final parameter set and therefore no multi-model inference cost.

---
