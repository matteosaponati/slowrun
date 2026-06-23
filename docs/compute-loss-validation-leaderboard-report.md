# Validation Checkpoint and Leaderboard Compute Plot

## Result

This result node documents the three-panel validation-only compute plot created
from the 1-H100 proxy baseline, the reproduced 8-H100 Tiny baseline, and the
public Slowrun Tiny leaderboard.

![Validation checkpoints and leaderboard best losses](assets/compute-loss-validation-leaderboard-zoom.png)

## Plot Construction

The plot has three panels:

1. Measured validation checkpoint overview for the 1-H100 proxy and 8-H100
   baseline runs.
2. A zoomed 1-H100 final-readout panel, showing the final logged validation
   checkpoint, EMA/reported-best readout, and checkpoint-average readout.
3. A zoomed public Tiny leaderboard panel, showing the 14 successful public
   leaderboard best-validation endpoints from the baseline through the current
   record.

The x-axis is cumulative scheduled training FLOPs on a log scale.

## Measured Checkpoint FLOPs

For measured checkpoints from our own runs, compute is derived from the logged
validation step:

```text
checkpoint compute = validation step * run-specific FLOPs per optimizer step
```

The run-specific FLOPs per optimizer step are:

| Run | FLOPs / optimizer step |
| --- | ---: |
| 1-H100 proxy | `1.448065e14` |
| 8-H100 baseline | `1.148409e15` |

These were computed from each run's scheduled total FLOPs divided by optimizer
steps:

```text
FLOPs per step = total scheduled FLOPs / optimizer steps
```

## Public Leaderboard Endpoint FLOPs

The public Tiny leaderboard reports validation loss and runtime, not exact
per-architecture FLOPs. Therefore the leaderboard endpoint x-positions are a
reported-time proxy:

```text
leaderboard compute =
  8-H100 baseline scheduled FLOPs * reported leaderboard minutes / 14.09
```

where `14.09` minutes is the measured training time from our reproduced 8-H100
Tiny baseline. These magenta leaderboard points should therefore be read as
reported-time endpoint comparisons, not exact per-architecture FLOP
measurements.

## Readouts

For the 1-H100 run:

| Readout | Validation loss |
| --- | ---: |
| Final logged validation checkpoint | `3.765079` |
| EMA / reported best | `3.739511` |
| Checkpoint average | `3.754803` |

For the 8-H100 run:

| Readout | Validation loss |
| --- | ---: |
| Final logged validation checkpoint | `3.360659` |
| Checkpoint average / reported best | `3.310179` |
| Final EMA | `3.327983` |

The key distinction is that the 8-H100 reproduced best value came from
checkpoint averaging, while the 1-H100 reported best came from EMA because the
1-H100 checkpoint-average readout was worse than EMA.

## Inputs

- Plot: `docs/assets/compute-loss-validation-leaderboard-zoom.png`
- Measured trajectory table: `docs/assets/compute_loss_trajectories.csv`
- Measured trajectory summary: `docs/assets/compute_loss_trajectories_summary.json`
- Tiny leaderboard endpoint table: `docs/assets/slowrun_tiny_leaderboard_points.csv`
- Source note: `docs/compute-loss-scaling-note.md`
- Branch: `baseline-1-H100`
- Head commit at report creation: `0861d340af58411861bc11349579fb2f799b1e3e`

## Interpretation

The 1-H100 proxy run is not intended to match the absolute 8-H100 Tiny
leaderboard loss. It is a cheaper compute anchor. The plot makes the comparison
explicit: the 1-H100 proxy final readouts live around `4.09e17` scheduled FLOPs,
while the 8-H100 Tiny leaderboard endpoints cluster around `3.2e18` to
`3.46e18` scheduled-FLOP proxy. This is why the figure uses separate zoomed
panels instead of forcing all endpoint labels into a single narrow viewport.
