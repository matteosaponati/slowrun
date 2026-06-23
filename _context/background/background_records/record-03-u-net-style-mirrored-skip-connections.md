# Record 3 — U-Net-style mirrored skip connections

Part of: [background records index](INDEX.md)

| Field | Value |
|---|---|
| Validation loss | 3.395 |
| Delta vs prior | −0.015 |
| Cumulative gain | −0.033 |
| Reported time | 14.5m |
| Date | 03-03 |
| Leaderboard description | U-Net architecture |

## Archived Section 5.2 Record 3 — U-Net-style mirrored skip connections

**Loss:** 3.395  
**Leaderboard improvement:** −0.015  
**PR:** [#20](https://github.com/qlabs-eng/slowrun/pull/20)  
**Commit:** [`0e6280b`](https://github.com/qlabs-eng/slowrun/commit/0e6280bb7f3673cf84e46a9b7cf7818b24511ed6)

### What changed

The 16 blocks are divided into an eight-layer encoder half and an eight-layer decoder half. Outputs from layers 0–7 are stored. Before layers 8–15, the stored states are added in reverse order.

The mapping is:

```text
output of layer 7 → input to layer 8
output of layer 6 → input to layer 9
...
output of layer 0 → input to layer 15
```

For decoder layer \(8+j\):

\[
x_{8+j} \leftarrow x_{8+j}+s_j h_{7-j}
\]

where each \(s_j\) is a learned scalar initialized to 1.

### Exact execution order

The skip is added **before** the decoder block’s residual/input-reinjection transform and attention/MLP operations.

At layer 8, the current state is already the output of layer 7, and the first stored skip is also layer 7’s output. Consequently, the first decoder transition initially receives a doubled layer-7 representation. Later decoder layers receive progressively earlier encoder states.

### Optimization

The eight skip weights:

- use AdamW rather than Muon;
- use `0.01 × scalar_lr`;
- have no weight decay.

### Why it can help

The mirrored paths shorten information and gradient routes through depth. Later layers can combine high-level states with representations produced earlier in the trunk instead of reconstructing all lower-level information through the ordinary residual stream.

---
