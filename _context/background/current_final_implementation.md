# Current Final Implementation

This file is the single-file index and summary for the current final Tiny-track implementation linked from [`general.md`](general.md). It focuses on the final **3.307 validation-loss** recipe, not the chronological leaderboard sequence.

## Quick Links

- [Result](#result)
- [Architecture summary](#architecture-summary)
- [Training summary](#training-summary)
- [Optimization and regularization](#optimization-and-regularization)
- [Systems summary](#systems-summary)
- [Validation and readout](#validation-and-readout)

## Result

| Field | Value |
|---|---:|
| Final validation loss | **3.307** |
| Previous public record | 3.315 |
| Improvement from previous record | -0.008 |
| Original Tiny baseline | 3.428 |
| Total improvement from baseline | -0.121 |
| Reported training time | 14.1 minutes |
| Hardware constraint | one 8xH100 node |
| Training-time cap | 15 minutes |
| Final PR | [#94](https://github.com/qlabs-eng/slowrun/pull/94) |
| Final commit | [`d1fbdb7`](https://github.com/qlabs-eng/slowrun/commit/d1fbdb76386347f1097ed051f4bebaef2c17758d) |

## Architecture Summary

The final model is a 16-layer, width-1024 transformer with 8 attention heads, 8 KV heads, 2,048-token context length, untied input/output embeddings, and a padded vocabulary of 50,304 tokens. Its exact code-derived parameter count is **316,935,848**.

The final architecture combines:

- SwiGLU MLPs with hidden width 2,816.
- Alternating short/full attention windows using the `SSSL` pattern.
- Half-truncated RoPE, leaving part of each head position-invariant.
- Q/K normalization before attention.
- Partial key offset on full-context layers.
- Alternating value-embedding residual projections from the original token embedding.
- Token-dependent per-head attention gates.
- Learnable Exclusive Self-Attention across all 16 layers.
- Mirrored U-Net-style skip connections from the first half of the trunk into the second half.
- Learned residual scaling and original-embedding reinjection before each block.

## Training Summary

The final recipe trains for 15 epochs with a global token batch of 524,288. It uses one recurrent trunk pass for the first 70% of training and two weight-shared trunk passes for the final 30%. The first recurrent pass is detached, so only the final pass participates in backpropagation.

The objective begins with multi-token prediction:

- next token with weight 1.0;
- token `t+2` with initial weight 0.5;
- token `t+3` with initial weight 0.25.

The auxiliary future-token targets anneal away during the first 66% of training. After that point, training is ordinary next-token prediction.

## Optimization And Regularization

The optimizer remains a hybrid distributed Muon/AdamW setup:

- Muon handles large transformer matrices.
- AdamW handles embeddings, LM head, residual scalars, U-Net skip weights, attention gates, and XSA scalars.
- Weight decay follows a three-phase schedule: `0.8 -> 0.1 -> 0.93`.
- Main learning rate is flat through about 60% of training, then warms down over the final 40%.
- Final-four-epoch cosine LR cycles create late checkpoints for parameter averaging.
- EMA is maintained every 10 optimizer steps.
- Late checkpoints are combined with recency-weighted averaging.

## Systems Summary

The trunk runs in BF16 and uses FlashAttention-3 on Hopper GPUs. The training output-loss path uses a custom FP8 route around the LM-head projection and cross-entropy computation, while validation remains a conventional BF16 next-token evaluation.

This systems work matters because the 15-minute cap makes speed part of the algorithmic budget: the FP8 output-loss path helps make room for multi-token prediction and late recurrence while staying within the reported time limit.

## Validation And Readout

Validation uses standard next-token cross-entropy only. It does not evaluate the weighted multi-token objective.

The script evaluates raw checkpoints, bias-corrected EMA weights, and a recency-weighted checkpoint average. PR #94 reports **3.307 validation loss in 14.1 minutes**, but it does not publicly identify whether the winning readout came from the raw model, EMA, or checkpoint average. The safest description is that **3.307 is the best result of the complete final training-and-parameter-averaging pipeline**.
