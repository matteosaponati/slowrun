# Record 10 — Document-level reshuffling and repacking

Part of: [background records index](INDEX.md)

| Field | Value |
|---|---|
| Validation loss | 3.332 |
| Delta vs prior | −0.013 |
| Cumulative gain | −0.096 |
| Reported time | 14.7m |
| Date | 04-24 |
| Leaderboard description | Document-level shuffling |

## Archived Section 5.9 Record 10 — Document-level reshuffling and repacking

**Loss:** 3.332  
**Leaderboard improvement:** −0.013  
**PR:** [#76](https://github.com/qlabs-eng/slowrun/pull/76)  
**Commit:** [`a473277`](https://github.com/qlabs-eng/slowrun/commit/a4732774888d535f681295de4ef1c66a57a3cc60)

### Previous behavior

The original pipeline prepared fixed 2,049-token rows once. Training could shuffle the order of those rows every epoch, but the token neighbors and packing boundaries inside a row remained fixed.

### New behavior

The prepared file stores:

- a flat token tensor;
- document-start offsets;
- BOS/EOT metadata;
- the canonical sequence-shuffle seed.

At each training epoch with document shuffling enabled, the loader:

1. permutes whole documents with a deterministic epoch seed;
2. concatenates them in that new order;
3. cuts the stream into fresh 2,049-token rows;
4. shuffles the resulting rows again;
5. shards batches across DDP ranks.

Inputs are the first 2,048 tokens and targets are the next 2,048 tokens.

### What it does and does not do

It **does** alter training packing contexts and boundaries. A token may be preceded by a different document on each epoch.

It **does not** add an intra-document attention mask. Cross-document attention remains possible; the change makes those accidental cross-document contexts vary instead of remaining fixed.

Validation loading is unchanged and does not use document reshuffling.

### Why it can help

With many repetitions of only 100M unique tokens, fixed packing becomes a source of spurious memorization. Repacking acts as a data-level regularizer and creates additional context diversity without adding external text.

This was one of the largest single leaderboard advances after SwiGLU and U-Net.

---
