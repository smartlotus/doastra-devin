# Fixed recovery-path prediction diagnostic

Status: prepared and qualified, **not launched**. New run: `runs/recovery_path_fit_20261014`. Contract digest: `6128d4ad12d5db42252b08f7e75bd0042846385da5f8a275c13b8da34cb7fb67`.

## Why this evidence is needed

The completed N33 recipe remains closed. Both candidates fail at the known B bank despite actual exposure to all eight teacher-path contexts. Teacher first-six actions change arm posture but do not move the block; movement starts at continuation action40. The current web decision recommends first locating conditional action-fitting errors before paying for a weak six-action handoff experiment.

The completed saved-output availability audit found only4 of32 required same-input predictions. Later on-policy chunks have different camera windows and cannot replace the missing28 teacher-conditioned predictions. Aggregate MAE and repeated training exposure cannot locate the error phase. This diagnostic purchases the fixed missing grid, not new training or a successful-method claim.

## Frozen inputs and outputs

- Models: actual N33 `control_6101`, `candidate_6101`, `candidate_6102`, `control_6102` endpoints at200 additional updates/3800 total optimizer steps; no endpoint selection.
- Inputs: eight stored266-dimensional B teacher-conditioning features at600/606/612/618/624/630/636/642. No encoder invocation, images regenerated or teacher query.
- Four batches of eight inputs: at most32 full H6 predictions. One reserved attempt per model; uncertain uncommitted attempts cannot be silently repeated.
- Labels: original teacher physical targets and normalized coordinates, with45 actual valid lanes per model. At642, only3 lanes are valid; unexecuted lanes remain masked.
- Metrics: first-lane physical target L2 inmm, legal H6 normalized coordinate MAE and legal mean lane target L2 inmm, reported at every fixed teacher step.
- Phase bins: initial600; pre-motion606–630; motion onset636; terminal642. All32 cells remain visible; no independent confidence interval from these correlated known contexts.
- Each model's first-cut output must agree with its archived exact-input GPU output within1e-6m, a technical numerical-identity check rather than an efficacy threshold.

All computation uses actual NVIDIA RTX5060Laptop CUDA:0, float32 and disabled TF32 matmul. No CPU policy-forward fallback, optimizer, new reset, rollout, teacher query or helper intervention. The source/feature/label/endpoint/bank-independent audit bindings are frozen in the contract.

## Cost and controls

Hard active-worker cap120 seconds after resource admission, covering data/model loading, predictions and commits. No automatic budget extension or downstream training/rollout. Synthetic qualification v3 measured the same head architecture/shape; its complete engineering wall time includes three independent resource admissions and is recorded in the native receipt. Formal trained-endpoint elapsed cost has not yet been measured.

Native v1 was blocked before any forward by the historical any-GPU-PID rule. That failure and source archive remain. New admission is local to this worker: retain the common exact-run ownership protocol, ProjectLock and known-lab owner exclusion, then use three device-capacity/pressure observations. Minimum free2GiB reserves1GiB for CUDA runtime and1GiB desktop margin; synthetic peak Torch reservation was about34MiB. The sustained-utilization limit is scoped to this tiny diagnostic, not a general project rule. WDDM per-process `[N/A]` is UNKNOWN and not a sole refusal reason. No external process is killed and no old shared gate is modified.

Manual user entries:

- `发车恢复路径拟合.bat` — new frozen run only.
- `暂停恢复路径拟合.bat` — request STOP; at most the current eight-output batch completes/commits before the safe boundary.
- `恢复恢复路径拟合.bat` — exact unfinished run, same sources/inputs/charges, committed batches skipped.
- `监控恢复路径拟合.bat` — read-only TUI; Q closes observation only.
- `查看恢复路径拟合.bat` — state/actual owner/dispatcher identity.

The reused timer's generic pause metadata refers to optimizer/simulation boundaries; this diagnostic's actual qualified safe boundary is the committed head batch, with zero optimizer/simulation operations. The run contract and these operations define that scope.

An abrupt crash between a reserved forward and its committed receipt produces a technical incomplete run, not permission to buy another eight predictions. Manual pause/resume was qualified; full process-crash output recovery was not claimed.

## Outcome-to-decision interpretation

If later teacher-path predictions are inaccurate relative to matched controls, inspect the stage-specific supervision/capacity/optimization mechanism before a six-step intervention. If teacher-conditioned outputs are accurate yet closed-loop B still fails, learner-visitation shift and feedback sensitivity become more plausible candidates. No finite error threshold here proves either causal explanation; task control may be sensitive to small residual errors.

No automatic N34 launch, helper-length extension, additional endpoint, optimization update, new context or confirmation pool. Independent autonomous behavior and novelty remain necessary for a later new-method paper. The closed stage-one empirical manuscript is unchanged.

## Authorization

Development, raw-data inspection and synthetic qualification were performed within the project's authorized development/verification scope. A web recommendation grants no execution authority. The **formal32 trained-endpoint predictions require the user's specific launch instruction**, as project AGENTS requires for new formal launch scope. READY and BAT arguments alone supply none.
