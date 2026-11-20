# G1 fixed-endpoint Gaussian-noise removal

Status: prospective fixed design; formal execution is tracked only in the run state. No new training is permitted.
This supersedes the initial untrained five-component sketch before any fitting.
Its synthetic head/checks are retained only as unused development provenance.

## Evidence and question

Historical G1 already trained two four-component heads on the original FTE
conditioning and demonstration windows. Its sampled policies were reported as
0/20 for each seed; the source/head/checkpoint identities remain unchanged.
The saved-endpoint diagnosis now checks the exact G1 source hash, both original
checkpoint hashes, all feature-cache hashes and original action normalization.
On 223 validation demonstration windows, highest-weight component-center RMSE
is 4.6755/4.4916 mm, whereas analytically expected sampled RMSE is
54.3792/42.5082 mm. Within-component noise dominates this arithmetic. The
highest-weight component has positive pre-clamp log-standard-deviation on
2/12 and 1/12 coordinates, respectively, across these windows; clamp at zero
therefore gives normalized standard deviation 1 and a locally zero derivative.
This describes current endpoint outputs, not their full optimization history.

The question is whether removing only within-component Gaussian noise improves
closed-loop behavior while preserving the categorical distribution. Old G1
0/20 alone cannot distinguish unsuitable centers from unsuitable sampling
variance. No encoder update, new mixture fit or claim of original-policy
multimodal collapse is warranted by these observations.

## Fixed comparison to implement

- Reuse G1 endpoints 716883e2d6a4417da1272a9dfda23234ab72358b828a2d6bdda5e5a6789a9436
  and b3b20b380b8b627d6d6b442313a5cdd82fa8ecaa12971522450b45de0da9929b.
  Four components, original clamped scales, trained encoder and normalization
  remain byte-identical. Zero optimizer updates, new labels or teacher queries.
- Control: original categorical component plus its diagonal Gaussian draw.
  Candidate: the same categorical draw's full six-control center. Both consume
  the Gaussian random draw so omission of the noise does not itself shift
  subsequent random-number consumption. This is NOT argmax-component selection.
- Two seeds, 20 newly materialized eligible home reset states shared by both
  heads and both readouts: 80 episodes. Eligibility is geometric only. Confirm
  reset-ID disjointness from prior mainline pools before freezing. Never select
  states based on teacher or student success. Inference seed 1000000+reset ID.
- H6, at most 1000 executed controls, original simultaneous 15 mm/5 degree goal.
  At most 13360 base inference calls plus 240 counted replay attempts. Time is
  advisory; manual STOP and scientific attempt caps remain binding. No extra
  seeds, component/scale adjustments, endpoint selection or automatic training.
- Preserve logits, categorical indices, component centers, proposed Gaussian
  noise, sampled/candidate outputs, camera receipts, physical-state identity and
  applied-lane accounting. The Gaussian is generated but unapplied in candidate.

## Reading fixed before new closed-loop outcomes

Primary: candidate minus sampled-control success for each retained endpoint.
Report paired reset intervals, all discordances and exact McNemar tests with a
separate two-test Holm family. A positive developmental signal requires a
strictly positive paired-interval lower bound for both heads. Otherwise close
this readout version without tuning. This is a fresh-pool deployment
intervention on retained endpoints, not independent optimizer-seed replication
or a new algorithm. Higher mean success alone is insufficient for admission.

If noise removal helps, it supports an execution-variance explanation for these
endpoints on this pool; it does not prove all historical G1 failures share that
cause. If it does not help, accurate demonstration centers are insufficient for
closed-loop recovery and the training-distribution gap remains relevant. Neither
outcome proves distributional policies ineffective. No FTE superiority claim is
possible without a contemporaneous matched reference comparison.

## Implementation and qualification

`readout.py` reproduces original G1 sampled actions and post-forward CUDA RNG
bit-exactly on saved real conditioning, for both endpoints. Candidate readout
preserves the categorical selection and RNG and returns the selected center.
These checks establish decode semantics, not live rendering or task success.

The final live evaluator and short native rehearsal pass for both endpoints and
both readouts: actual NVIDIA CUDA/OpenGL, per-call attempt ledger, raw outputs,
and episode-boundary STOP/exact resume (8 continuous versus 1+7 resumed,
8 calls in each path; committed bytes unchanged). The final raw audit also
reconstructs physical pairing, action lanes, noise removal and GPU head outputs.
The existing supervisor/read-only TUI and five named BATs are integrated.
Fresh reset materialization, input/source freeze and formal dispatch remain
separate operations; see the run state for their current execution status.
Freeze only after a genuine short native rehearsal on already-used P1 states;
new 20 states remain policy-unopened until formal evaluation. Original G1 is
COMPLETE and must not be resumed or rewritten.

The user publication Goal authorizes this bounded mainline preparation and a
later qualified launch. Expected evaluation is roughly 15-30 minutes after
qualification, refined from actual native throughput; this is not a live ETA.

## Prior art and rejected extra work

Robomimic's official GMMActorNetwork uses low-noise evaluation and illustrates
why deployment sampling is an explicit policy choice:
https://github.com/ARISE-Initiative/robomimic/blob/master/robomimic/models/policy_nets.py
(primary source inspected 2026-10-13). The implementation above retains G1's
own sampling exactly for the control; it does not claim to reproduce Robomimic.
The earlier five-component, 6000-update idea is cancelled before training.
A new architecture is unnecessary to test the observed variance issue.
