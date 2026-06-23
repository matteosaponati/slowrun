# Record 1 — Baseline

Part of: [background records index](INDEX.md)

| Field | Value |
|---|---|
| Validation loss | 3.428 |
| Delta vs prior | — |
| Cumulative gain | — |
| Reported time | 13.7m |
| Date | 03-02 |
| Leaderboard description | Baseline |

## Archived Section: The Original Tiny Baseline

**Leaderboard result:** 3.428  
**Reported time:** 13.7 minutes  
**Date:** 2 March 2026  
**Commit:** [`22c1618`](https://github.com/qlabs-eng/slowrun/commit/22c1618d843a692384b0329f309ddfb4b5df9ff6)

Although the README calls it a “300M transformer,” the exact parameter count implied by the baseline code and padded vocabulary is approximately **312,739,872 parameters**.

## 3.1 Core model dimensions

| Property | Baseline value |
|---|---:|
| Transformer blocks | 16 |
| Hidden width | 1,024 |
| Attention heads | 8 |
| KV heads | 8 |
| Head dimension | 128 |
| Context length | 2,048 |
| MLP hidden width | 4,096 |
| Vocabulary | GPT-2, 50,257 real tokens |
| Padded vocabulary | 50,304 |
| Input/output embeddings | Untied |
| Dropout | 0.1 on the projected attention residual |
| Epochs | 16 |
| Total token batch | 524,288 |
| Per-GPU microbatch | 16 sequences |

Because the number of KV heads equals the number of query heads, this is ordinary multi-head attention rather than grouped-query attention.

## 3.2 Baseline block

For hidden state \(x\), each block performs pre-normalized attention and pre-normalized MLP updates:

\[
x \leftarrow x + \operatorname{Attention}(\operatorname{RMSNorm}(x))
\]

\[
x \leftarrow x + W_2\left(\operatorname{ReLU}(W_1\operatorname{RMSNorm}(x))^2\right)
\]

The RMS normalization is the functional PyTorch form without a learned affine scale.

## 3.3 Baseline features that were already advanced

The original Tiny baseline already included much more than a plain GPT:

### Q/K normalization

Queries and keys are RMS-normalized after RoPE and before the attention dot product. This controls attention-logit scale.

### Alternating short and full attention windows

The pattern is `SSSL`, repeated through the 16 layers:

- `S`: causal window of 1,024 tokens;
- `L`: full 2,048-token context;
- the final layer is forced to full context.

This reduces attention work while retaining periodic global information exchange.

### Value-embedding residuals

On alternating layers—eight of the sixteen—the original normalized token embedding \(x_0\) is projected into value space and added to the normal value tensor:

\[
v_i = W^V_i x + 2\sigma(G_i x_{:32})\odot V^{(0)}_i(x_0)
\]

The value gate is zero-initialized, so \(2\sigma(0)=1\): the value-embedding residual begins fully active.

### Learned residual and input-reinjection scalars

Before each transformer block:

\[
x_i \leftarrow \lambda_i x_i + \gamma_i x_0
\]

The baseline initializes \(\lambda_i=1.0\) and \(\gamma_i=0.1\).

### Logit softcapping

Before cross-entropy, logits are transformed as:

\[
z \leftarrow 15\tanh(z/15)
\]

This smoothly limits extreme logits while preserving gradients.

### Hybrid Muon/AdamW optimization

- Large transformer and value-projection matrices use distributed Muon.
- Embeddings, LM head, and scalar parameters use AdamW.
- Muon includes matrix orthogonalization, variance reduction, momentum, and cautious weight decay.

This optimizer structure remains central to the final record.

## 3.4 Baseline parameter allocation

| Component | Parameters |
|---|---:|
| Input embedding | 51,511,296 |
| LM head | 51,511,296 |
| Q/K/V/output attention matrices | 67,108,864 |
| ReLU² MLP matrices | 134,217,728 |
| Value-embedding projections | 8,388,608 |
| Value gates and scalar parameters | 2,080 |
| **Total** | **312,739,872** |

---
