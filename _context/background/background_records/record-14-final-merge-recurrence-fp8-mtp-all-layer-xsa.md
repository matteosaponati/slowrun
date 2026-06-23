# Record 14 — Final merge: recurrence + FP8 MTP + all-layer XSA

Part of: [background records index](INDEX.md)

| Field | Value |
|---|---|
| Validation loss | 3.307 |
| Delta vs prior | −0.008 |
| Cumulative gain | −0.121 |
| Reported time | 14.1m |
| Date | 06-14 |
| Leaderboard description | Merge recurrence with latest changes |

## Archived Section 5.13 Record 14 — Final merge: recurrence + FP8 MTP + all-layer XSA

**Loss:** **3.307**  
**Leaderboard improvement:** −0.008  
**Reported time:** **14.1 minutes**  
**PR:** [#94](https://github.com/qlabs-eng/slowrun/pull/94)  
**Commit:** [`d1fbdb7`](https://github.com/qlabs-eng/slowrun/commit/d1fbdb76386347f1097ed051f4bebaef2c17758d)

### What was merged

The final submission combines:

- the recurrence branch’s late one-pass-to-two-pass schedule and BPTT=1 implementation;
- the FP8 branch’s fused MTP training path;
- XSA on all sixteen layers;
- the accumulated architecture, data, regularization, EMA, SWA, and checkpoint-averaging stack.

### Final branch choices

It uses the recurrence branch’s later defaults:

- 15 epochs;
- LR warmdown fraction 0.4;
- final weight decay 0.93;
- maximum two recurrent iterations;
- final 30% at two iterations.

It adds the FP8 branch’s:

- three-offset MTP objective;
- 66% MTP annealing window;
- all-layer XSA;
- custom FP8/CUDA output-loss path.

### Reporting limitation

PR #94 states only “3.307 val loss, 14.1 mins.” It does not identify whether 3.307 came from the raw model, bias-corrected EMA, or recency-weighted checkpoint average. The script evaluates all three and records the best validation loss. The safest description is therefore:

> 3.307 is the best result of the complete final training-and-parameter-averaging pipeline; the PR does not disclose the precise winning readout.

---
