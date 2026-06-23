# Record 2 — SwiGLU

Part of: [background records index](INDEX.md)

| Field | Value |
|---|---|
| Validation loss | 3.410 |
| Delta vs prior | −0.018 |
| Cumulative gain | −0.018 |
| Reported time | 14.4m |
| Date | 03-02 |
| Leaderboard description | SwiGLU |

## Archived Section 5.1 Record 2 — SwiGLU

**Loss:** 3.410  
**Leaderboard improvement:** −0.018  
**PR:** [#16](https://github.com/qlabs-eng/slowrun/pull/16)  
**Commit:** [`efa7f2e`](https://github.com/qlabs-eng/slowrun/commit/efa7f2ed81ac0b2aa9d5954c9b56ee56786c1934)

### What changed

The baseline ReLU² MLP:

\[
W_2\left(\operatorname{ReLU}(W_1x)^2\right)
\]

was replaced by SwiGLU:

\[
W_o\left(\operatorname{SiLU}(W_gx)\odot W_vx\right)
\]

The intermediate width is computed as:

```python
hidden = 256 * ceil((8 * d_model / 3) / 256)
```

For \(d_{model}=1024\), this gives **2,816**.

### Implementation details

The MLP now contains three bias-free matrices:

- gate projection: `1024 → 2816`;
- value projection: `1024 → 2816`;
- output projection: `2816 → 1024`.

The merged code change is specifically the MLP conversion. Despite exploratory wording in the PR title, the accepted script does not add a separate per-dimension residual-gating system at this stage.

### Parameter effect

The baseline ReLU² MLP uses:

\[
2\times1024\times4096 = 8{,}388{,}608
\]

parameters per block. SwiGLU uses:

\[
3\times1024\times2816 = 8{,}650{,}752
\]

parameters per block. Across sixteen blocks this adds exactly **4,194,304 parameters**.

### Why it can help

The multiplicative gate allows each token to control which MLP features are active. It gives the feed-forward sublayer a richer input-dependent interaction than a fixed pointwise nonlinearity, while keeping the parameter and FLOP increase modest.

---
