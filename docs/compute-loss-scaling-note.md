# 8-H100 vs 1-H100 Loss-Compute Anchor

This note compares the completed Tiny last-record 8-H100 baseline reproduction
against the 1-H100 proxy baseline. The goal is to view training loss and
validation loss against cumulative scheduled training compute, in the same
spirit as a loss-scaling plot, while being explicit that two runs are anchors
and do not fit a scaling law.

![Train and validation loss vs cumulative scheduled compute](assets/compute-loss-trajectories-logx.png)

The separate validation-only zoom below overlays the public Tiny-track
leaderboard best validation losses from the baseline through the current record.

![Validation checkpoints and leaderboard best losses](assets/compute-loss-validation-leaderboard-zoom.png)

## Method

The x-axis is a true log scale over cumulative scheduled training compute:

```text
total scheduled FLOPs = average scheduled FLOPs/token * effective train tokens
compute per step = total scheduled FLOPs / optimizer steps
cumulative compute at step s = s * compute per step
```

The 8-H100 baseline is normalized to `1.0x` compute. The 1-H100 proxy was
configured to be approximately one eighth of that budget, and the measured
scheduled compute ratio is `0.124987x`.

Validation checkpoints are plotted at their actual training step converted to
compute. Step-0 validation is included in the data table, but omitted from the
log-scale plot because zero compute cannot be represented on a log axis.

The diamond markers show the reported best validation losses from
`result.json`, placed at total scheduled compute. These are distinct from the
best logged validation checkpoint: the 8-H100 run reports a lower checkpoint
average validation loss (`3.310179`) than the best validation checkpoint logged
during training (`3.343083`).

In the three-panel validation-only figure, the left panel shows the measured
validation checkpoint curves, the middle panel zooms the 1-H100 final readouts,
and the right panel zooms the public Tiny-track leaderboard endpoint records.
The magenta markers show the recorded best validation loss of each successful
Tiny-track leaderboard entry, starting from the public baseline (`3.428`) and
ending at the current public record (`3.307`).

For our measured 1-H100 and 8-H100 checkpoints, FLOPs are computed from the
logged validation step:

```text
checkpoint compute = validation step * run-specific FLOPs per optimizer step
```

The run-specific FLOPs per optimizer step are:

| Run | FLOPs / optimizer step |
| --- | ---: |
| 1-H100 proxy | `1.448065e14` |
| 8-H100 baseline | `1.148409e15` |

For the public leaderboard endpoints, the README gives reported runtime rather
than exact architecture-specific FLOPs, so those points use a compute proxy:

```text
leaderboard compute = 8-H100 baseline scheduled FLOPs
                      * reported leaderboard minutes / 14.09
```

Here `14.09` minutes is the measured training time from our 8-H100 reproduction.
This keeps the x-axis in the same units as the run trajectories, but the
leaderboard overlay should be read as a reported-time endpoint comparison, not
as exact per-architecture FLOP accounting.

For the 1-H100 run, the final logged validation checkpoint was `3.765079` at
step `2669`. The final post-training readouts were:

| 1-H100 readout | Validation loss |
| --- | ---: |
| Final logged validation checkpoint | `3.765079` |
| EMA / reported best | `3.739511` |
| Checkpoint average | `3.754803` |

For the 8-H100 run, the orange reported-best marker is the checkpoint-average
readout (`3.310179`), while the final logged validation checkpoint was
`3.360659`.

## Points

| Run | Total scheduled FLOPs | FLOPs / step | Normalized compute | Final train loss | Best logged val checkpoint | Reported best val | Final EMA val |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1-H100 proxy | `4.090784e17` | `1.448065e14` | `0.124987x` | `3.727123` | `3.765079` at step `2669` | `3.739511` | `3.739511` |
| 8-H100 baseline | `3.272967e18` | `1.148409e15` | `1.000000x` | `2.926936` | `3.343083` at step `2660` | `3.310179` | `3.327983` |

## Readout

Moving from the 1-H100 proxy endpoint to the 8-H100 baseline endpoint:

- Scheduled compute increases by `8.0008x`.
- Training loss improves by `0.800187`.
- Reported best validation loss improves by `0.429332`.
- Best logged validation-checkpoint loss improves by `0.421996`.
- The train-validation gap changes from about `0.012388` on the proxy run to
  about `0.383243` on the 8-H100 run when using reported best validation loss.

This is useful as a sanity-check anchor for the proxy idea: the smaller model is
not expected to match the absolute 8-H100 loss, but it should let us test
whether a change moves the loss in the same direction at a cheaper compute
point.

With only two compute points, the apparent slopes are descriptive only:

| Curve | Loss change per log10 compute |
| --- | ---: |
| Final train loss | `-0.886` |
| Reported best validation loss | `-0.475` |

The next useful step is to add more points at fixed implementation and dataset,
for example `0.25x`, `0.5x`, and possibly a repeat at `0.125x`, so that we can
separate actual compute scaling from run noise and proxy mismatch.

## Sources

- 8-H100 result: `runs/baseline-reproduction/remote-artifacts/result.json`
- 8-H100 final train loss: `runs/baseline-reproduction/remote-artifacts/train-final.log`
- 1-H100 result and final train loss: `runs/baseline-1-H100/report-artifacts/run-summary.json`
- 1-H100 FLOPs estimate: `runs/baseline-1-H100/flops-smoke.json`
- Endpoint anchor data: `docs/assets/compute_loss_points.csv` and `docs/assets/compute_loss_points.json`
- Trajectory data: `docs/assets/compute_loss_trajectories.csv` and `docs/assets/compute_loss_trajectories_summary.json`
- Validation-only leaderboard zoom: `docs/assets/compute-loss-validation-leaderboard-zoom.png`
- Tiny leaderboard overlay data: `docs/assets/slowrun_tiny_leaderboard_points.csv` and `docs/assets/slowrun_tiny_leaderboard_points.json`
- Tiny leaderboard source: `README.md` / <https://github.com/qlabs-eng/slowrun#tiny-track>
