# Short recovery control: new-state screening and conditional confirmation

Date: 2026-10-08. User authorization: “按照你建议的优先顺序进行，继续自动发车”.
This is a new, bounded L1 experiment. The completed teacher-anchored plan and
its negative D results remain unchanged; S1 is not reopened.

## Question and competing explanations

E2 rescued one of four training cases using three six-step DDIM-25 assists.
That small signal could reflect useful teacher control, merely another student
replan, or case-specific closed-loop variation. The present question is whether
the fixed short-assistance policy improves complete-task behavior on previously
unused home initial states and is better than the same-trigger replan control.

### Frozen policies and arms

Use the original chronological FTE seed6101 full checkpoint, its exact frozen
teacher encoder, processors and action normalization. Teacher weights and the
existing DDIM-25 override remain pinned. No training or hyperparameter search.

1. **FTE baseline:** existing H6 loop.
2. **Student replan control:** the same detector, cooldown and intervention cap
   as arm3; at each admitted intervention recompute another student six-action
   block from the same two observations and serve it.
3. **Short teacher assistance:** serve DDIM-25 raw[1:7] for one six-step block
   at each admitted intervention, then return to FTE.

The detector is exactly E2's: max per-lane L2 change in the student proposals
<=2mm for three consecutive replans; ten-replan cooldown; at most eight
interventions per episode. Simulator truth and contacts are evaluation signals
only, never trigger inputs. The detector does not claim to detect all failures.

All three policies share resident student/teacher assets during comparison;
policy differences do not coincide with loading/removing the generator.
Arm order rotates by reset index (a balanced three-arm cycle), assigned before
outputs. Every episode resets policy state and inference seed. Initial MuJoCo
state fingerprints must agree across the three arms for a reset, otherwise
that block is an engineering failure, not a policy failure to discard.

## Data and predeclared budget

Screening: **40 new home developmental initial states**, deterministic search
from reset seed20262001, at most400 probes. Conditional confirmation: a separate
**40 held-out home initial states**, search from20263001, at most400 probes.
Both lists are generated and frozen before any policy rollout or output. The
existing validity rule (dxy>15mm, yaw>5degrees, no block/Fixed_Jaw contact) is
retained and recorded. These nominal home-state subsets are not a spatial
generalization benchmark or new independent training cohort.

The old training, developmental20261301 window and final-evaluation20261201
window are untouched. All rejected initialization probes are listed. Separate
engineering rehearsal seeds20261901..20261960 cannot enter either analysis set.

Each attempt has the unchanged1000-step, dxy<=15mm AND yaw<=5degrees success
definition. One attempt per arm/reset. Each phase has an immutable1active-hour
cap: maximum2h if confirmation is admitted. Model loading, checksums and I/O
wall time are also reported; charged compute is not total device occupancy.

## Outcomes and automatic decision

Primary contrast: teacher assistance minus **student replan control**, paired
by reset. Secondary contrast: assistance minus FTE baseline. Report successes,
discordant pairs, descriptive exact two-sided McNemar p, paired bootstrap
interval, task-stage failures and full initial/final state/action trajectories.
Report actual intervention/teacher-query count, intervention outcomes, episode
wall time, total generation time, and latency p50/p95/max; p95 dominated by
student calls is not a worst-case real-time guarantee.

Finish all40 screening cases unless STOP, a technical failure or the fixed
resource cap prevents completion. **Admit held-out confirmation only if**:

- assistance yields at least4additional successes (+10pp) versus replan control;
- it yields at least4additional successes versus baseline;
- the exact primary paired McNemar p<=0.05;
- every attempt is valid, caps hold and initial-state fingerprints agree.

These are finite practical spending criteria, not a family-wide theory. They
are fixed before outputs. If screening misses, preserve the result and stop
this policy version without changing trigger/seed/budget. If screening passes,
automatically execute the already frozen confirmation with the same policies
and criteria; no repeated user authorization. Confirmation is independent of
screening initial states, not proof of method novelty or broad spatial transfer.
No third seed, RL, detector sweep or new diffusion training is launched.

## Evidence, runtime and delivery

Reuse the existing owner/GPU locks, detached project runtime, atomic episode
arrays+checksum receipts, stage ledgers, STOP and explicit resume markers.
Unit is one episode; uncommitted work may replay. Progress updates include
current phase/arm/seed, actual committed count, in-episode step, owner and
resource telemetry. Closing the monitor does not stop the worker.

Deliver the frozen contract/initial-state lists; full screen result, conditional
confirmation result or exact non-admission reason; mechanism/cost report;
success/failure sampled frames chosen by a predeclared first-by-seed rule;
acceptance evidence, source snapshot and verified private-branch code backup.
The run and Windows BATs are named explicitly for this experiment.
