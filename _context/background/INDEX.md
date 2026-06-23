# Background Index

This index points to the current split background files.

## Overview

- [Top-level background hub](general.md)
- [Current final implementation](current_final_implementation.md)
- [Chronological records index](background_records/INDEX.md)
- [Record files directory](background_records/)

## Current Final Implementation

- [Result](current_final_implementation.md#result)
- [Architecture summary](current_final_implementation.md#architecture-summary)
- [Training summary](current_final_implementation.md#training-summary)
- [Optimization and regularization](current_final_implementation.md#optimization-and-regularization)
- [Systems summary](current_final_implementation.md#systems-summary)
- [Validation and readout](current_final_implementation.md#validation-and-readout)

## Historical Records

- [Record 1: Baseline](background_records/record-01-baseline.md)
- [Record 2: SwiGLU](background_records/record-02-swiglu.md)
- [Record 3: U-Net architecture](background_records/record-03-u-net-style-mirrored-skip-connections.md)
- [Record 4: Per-head attention gating](background_records/record-04-input-dependent-gate-for-each-attention-head.md)
- [Record 5: Warmdown-ratio update](background_records/record-05-earlier-learning-rate-warmdown.md)
- [Record 6: Half-truncated RoPE, partial key offset, residual lambda=1.1](background_records/record-06-half-truncated-rope-partial-key-offset-and-residual-initialization.md)
- [Record 7: Weight-decay schedule](background_records/record-07-three-phase-weight-decay-schedule.md)
- [Record 8: EMA parameter averaging](background_records/record-08-exponential-moving-average-of-parameters.md)
- [Record 9: SWA and checkpoint averaging](background_records/record-09-swa-style-late-lr-cycles-and-recency-weighted-checkpoint-averaging.md)
- [Record 10: Document-level shuffling](background_records/record-10-document-level-reshuffling-and-repacking.md)
- [Record 11: Learnable XSA in first six layers](background_records/record-11-learnable-exclusive-self-attention-in-the-first-six-layers.md)
- [Record 12: Late 2x recurrence branch](background_records/record-12-late-two-pass-weight-shared-recurrence.md)
- [Record 13: FP8 MTP + full-layer XSA branch](background_records/record-13-fp8-multi-token-prediction-and-full-layer-xsa.md)
- [Record 14: Final merge](background_records/record-14-final-merge-recurrence-fp8-mtp-all-layer-xsa.md)
