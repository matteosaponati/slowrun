# Record 8 — Exponential moving average of parameters

Part of: [background records index](INDEX.md)

| Field | Value |
|---|---|
| Validation loss | 3.353 |
| Delta vs prior | −0.012 |
| Cumulative gain | −0.075 |
| Reported time | 14.9m |
| Date | 03-18 |
| Leaderboard description | EMA parameter averaging |

## Archived Section 5.7 Record 8 — Exponential moving average of parameters

**Loss:** 3.353  
**Leaderboard improvement:** −0.012  
**PR:** [#43](https://github.com/qlabs-eng/slowrun/pull/43)  
**Commit:** [`0092945`](https://github.com/qlabs-eng/slowrun/commit/0092945e4bf570fdb90fbdf2f1b311361288ea0b)

### What changed

Every ten optimizer updates, a separate parameter copy is updated:

\[
\theta_{EMA}\leftarrow \beta\theta_{EMA}+(1-\beta)\theta
\]

The code parameterizes the decay by epoch rather than directly setting \(\beta\):

```python
beta = ema_decay_per_epoch ** (update_every / steps_per_epoch)
```

with defaults:

- update every 10 steps;
- `ema_decay_per_epoch = 0.15`.

At the end, because the EMA accumulator starts at zero, it applies bias correction:

\[
\hat\theta_{EMA}=\frac{\theta_{EMA}}{1-\beta^K}
\]

where \(K\) is the number of EMA updates.

### What was measured

The PR reported two runs in which ordinary final losses of approximately 3.365–3.367 became EMA losses of approximately 3.352–3.353.

### Why it can help

The raw optimizer endpoint is one point on a noisy trajectory. EMA produces a temporally smoothed solution, reducing sensitivity to late high-frequency updates and to the exact stopping step.

### Cost

It stores one additional copy of every parameter. In this track, that memory cost is acceptable and inference still uses one model after the EMA weights are copied into the main parameters.

---
