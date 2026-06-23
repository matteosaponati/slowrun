# NanoGPT Slowrun Tiny Track

**Status snapshot:** 22 June 2026  
**Repository:** [`qlabs-eng/slowrun`](https://github.com/qlabs-eng/slowrun)  
**Track constraint:** one 8xH100 node, at most 15 minutes of reported training time  
**Current leaderboard result:** **3.307 validation loss in 14.1 minutes**  
**Current record commit:** [`d1fbdb7`](https://github.com/qlabs-eng/slowrun/commit/d1fbdb76386347f1097ed051f4bebaef2c17758d)  
**Record pull request:** [#94](https://github.com/qlabs-eng/slowrun/pull/94)

This file keeps the background-level synthesis, interpretation, caveats, and reproduction guidance. Detailed material that is already split out lives in:

- [`current_final_implementation.md`](current_final_implementation.md) for the current 3.307 implementation.
- [`background_records/INDEX.md`](background_records/INDEX.md) for the chronological record index.
- [`background_records/`](background_records/) for one markdown file per leaderboard record.

## Executive Summary

The Tiny track began with an already sophisticated approximately 313M-parameter transformer at **3.428 validation loss**. Over fourteen leaderboard entries, contributors reduced the record to **3.307**, an absolute improvement of **0.121 nats per token**.

That corresponds to:

- a **3.53% relative reduction in cross-entropy**;
- an approximate perplexity reduction from **30.81 to 27.30**;
- an **11.40% relative reduction in perplexity**.

The final result is not best understood as one isolated trick. It combines four kinds of progress:

1. **Representation and architecture**: richer MLPs, skip paths, attention gates, positional changes, value residuals, and Exclusive Self-Attention.
2. **Depth and supervision**: late recurrent refinement plus early multi-token supervision.
3. **Regularization and readout**: scheduled weight decay, EMA, late LR cycles, and checkpoint averaging.
4. **Data and systems engineering**: document repacking, BF16 transformer computation, FlashAttention-3, FP8 output-loss training, compilation, and distributed Muon/AdamW.

A useful one-sentence description of the winner is:

> A 16-layer, width-1024 transformer that receives denser multi-token supervision early, executes its weight-shared trunk twice late in training, and controls fixed-data overfitting with changing data packings, a three-phase weight-decay schedule, EMA, and recency-weighted checkpoint averaging.

## How To Interpret The Records

The leaderboard sequence is a record history, not a clean additive ablation table. The difference between adjacent rows is leaderboard progress, not necessarily the isolated causal effect of the newly named technique.

Several reasons matter:

- Some entries bundle multiple changes.
- Hyperparameters were retuned in later submissions.
- A single run can contain seed noise.
- The final score may come from EMA or checkpoint-averaged weights rather than raw final weights.
- The June records use branching recipes, not one strictly monotonic implementation stack.

The first ten improvements are mostly cumulative. The final four records branch and then merge:

```text
3.332 document-shuffle recipe
          |
          |-- 3.329 first-six-layer XSA
          |       `-- 3.315 FP8 MTP + all-layer XSA, without recurrence
          |
          `-- 3.324 late 2x recurrence, with XSA disabled and retuned schedules
                          |
                          `-- 3.307 final merge:
                              recurrence + FP8 MTP + all-layer XSA
```

Historical settings and final settings are not always the same. Two important examples:

- The warmdown record changed the warmdown fraction to **0.6**, but the final script uses **0.4**.
- The first weight-decay schedule ended at **1.25**, but the final script ends at **0.93**.

For the record-by-record details, use [`background_records/INDEX.md`](background_records/INDEX.md).

## What The Sequence Teaches

The gains came from a portfolio, not one dominant change. No single addition explains the full 0.121 validation-loss improvement. The strongest pattern is that architecture, data handling, regularization, objective design, parameter averaging, and systems speed all compound.

Fixed-data training changes what is valuable. With only 100M unique tokens repeated many times, validation performance is strongly affected by overfitting control, context variation, and parameter readout. Document-level repacking, late rising weight decay, EMA, and checkpoint averaging are therefore central rather than cosmetic.

Training-time supervision and late-time refinement are separated. Multi-token prediction adds denser early supervision and then anneals away. Recurrence activates late, when the model benefits from refinement without changing the validation objective.

Several successful additions begin as safe or near-safe modifications. XSA is initialized as an exact no-op, output projections are zero-initialized, and recurrent extra depth shares weights. These choices reduce the risk of destabilizing an already strong recipe.

Parameter averaging is part of the algorithm. The public record should not be read as only the endpoint of SGD-like optimization. EMA and late checkpoint averaging are part of the method used to obtain the best validation readout.

The final result is tightly coupled to Hopper systems behavior. Under a strict 15-minute cap, speedups are not just engineering cleanup; they create room for stronger training computation.

## Reproduction Notes

Use the final commit and final recipe before making changes. The canonical source is the 3.307 commit:

- [`tiny/train.py`](https://github.com/qlabs-eng/slowrun/blob/d1fbdb76386347f1097ed051f4bebaef2c17758d/tiny/train.py)
- [`tiny/cuda_kernels.py`](https://github.com/qlabs-eng/slowrun/blob/d1fbdb76386347f1097ed051f4bebaef2c17758d/tiny/cuda_kernels.py)

Hardware expectations matter. The reported result targets one 8xH100 node. FlashAttention-3 and the custom FP8 kernel are part of the intended path; fallback paths may run but should not be assumed to reproduce the timing.

Data preparation matters. The document-level reshuffling path depends on preserving document boundary metadata and deterministic epoch shuffling. Reusing old fixed rows changes the training distribution.

Preserve both timing definitions when reporting. PRs often distinguish training time from wall time, especially when import-time kernel compilation, data preparation, or validation overhead is involved.

Reproduce before modifying. Because several improvements are small and potentially seed-sensitive, first confirm the final baseline behavior in the target environment before attributing gains or regressions to a new change.

## Important Caveats

Adjacent leaderboard deltas are not causal estimates. They show public record movement, not isolated ablations.

Some submissions contain bundled or retuned changes. A row label is a useful shorthand, but the linked record file is the authoritative description of what changed.

The public validation set can influence iteration. Repeated submissions against the same public benchmark can shape choices even when no explicit training on validation data occurs.

Small improvements may be seed-sensitive. Deltas of a few thousandths should be interpreted carefully unless backed by repeated runs.

"FP8 model" would be misleading. The final transformer trunk is BF16; FP8 is used around the output-loss training path.

MTP does not use three separate heads. The final recipe uses one LM head scored against multiple shifted targets during early training.

The exact source of the final 3.307 readout is not public in PR #94. The script evaluates raw checkpoints, EMA, and checkpoint averages; the PR reports the final value but does not identify which readout won.

The status is time-dependent. This summary reflects the leaderboard and source state as of **22 June 2026**.

## Primary Sources

- [Repository README and Tiny leaderboard](https://github.com/qlabs-eng/slowrun#tiny-track)
- [Current `tiny/train.py`](https://github.com/qlabs-eng/slowrun/blob/d1fbdb76386347f1097ed051f4bebaef2c17758d/tiny/train.py)
- [Current `tiny/cuda_kernels.py`](https://github.com/qlabs-eng/slowrun/blob/d1fbdb76386347f1097ed051f4bebaef2c17758d/tiny/cuda_kernels.py)
- [Final merge PR #94](https://github.com/qlabs-eng/slowrun/pull/94)

Historical PR and commit links are included in the individual record files.
