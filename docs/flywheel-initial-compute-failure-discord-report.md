# Discord Report: Initial Flywheel Compute Approval/Acquire Failure

Hi, sharing a short report from today while trying to launch managed compute
for a Slowrun baseline experiment through Flywheel.

## Summary

I initially could not complete the Flywheel managed-compute approval/acquire
flow. The user-facing browser flow landed behind a Vercel Security Checkpoint
instead of a normal Flywheel approval page / compute flow. From my side, this
looked platform-side rather than repo-side: I was not yet running experiment
code, and the same local branch/config later worked after retrying the
Flywheel flow.

## What I Was Trying To Do

- Create/run a Flywheel experiment node for a 1xH100 80GB baseline proxy run.
- Use user-budget Flywheel credits.
- Provider/SKU target: Nebius `1gpu-16vcpu-200gb`.
- Node: `edae58a0-339e-5ffa-90c7-403d734bf32d`
- Intended run name / branch: `baseline-1-H100`

## What Happened

On the initial attempt, the compute approval/acquire path did not proceed
normally. The browser/auth step showed a Vercel Security Checkpoint page. There
was no useful experiment-side error at that point, because the compute instance
had not been acquired and no training command had started.

This made it hard to tell whether the grant/approval session was usable or
whether the request had been blocked by the web/security layer before Flywheel
could complete the normal approval flow.

## Why I Think It Was Not From The Experiment Repo

- The failure happened before any SSH host or GPU lease was usable.
- No training code was running yet.
- No repo/package/setup command had failed yet.
- Retrying later with the same experiment intent succeeded.

## Successful Retry Evidence

The later retry succeeded with a Flywheel approval session and compute grant:

- Approval session: `2c130817a0c74cdab8f4af6de1f14992`
- Compute grant: `eef72fcf-06f5-4057-9753-c7c3efdf33c0`
- Lease: `9ff09f80-8db5-4644-aed1-739363b4ae25`
- Provider: Nebius
- SKU: `computeplatform-e00rd6tq14adjee1xw::1gpu-16vcpu-200gb`
- Price: `385` cents/hour
- Lease activated: `2026-06-22T20:03:09Z`
- Lease released: `2026-06-22T21:02:53Z`
- Final lease state: released / instance terminated
- Total charged: `370` cents

After the retry, SSH worked, the H100 was visible, and the experiment completed.
So the issue appears to have been in the Flywheel approval/security/managed
compute path rather than the Slowrun training code.

## Request / Question

Could someone from the Flywheel side check whether the Vercel Security
Checkpoint can interrupt the managed-compute approval flow, and whether there
are logs for the earlier blocked attempt around this user/session/time window?

The ideal behavior would be either:

- the approval/acquire page completes normally, or
- Flywheel returns a clear actionable error saying that the browser/security
  checkpoint blocked the approval flow and that the user should retry or contact
  support.

Thanks!
