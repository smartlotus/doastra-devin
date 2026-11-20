# N6 manual launch package: spatial-coverage arms and a same-data Diffusion replication

Science scope, arm construction, reading rules and the explicit non-claims live in
`docs/N6_PLAN.md`. This file is the operations contract.

## What ships

| Piece | Path |
|---|---|
| Prepare (registers the full expert pool, builds arm bundles) | `scripts/n6_data.py` -> `runs/n6_prepare/` |
| Diffusion student (architecture, batch layout, probe) | `scripts/n6_diffusion.py` |
| Coordinator | `scripts/n6_pipeline.py`, config `configs/n6.json` |
| Read-only TUI (two groups, per-condition panel) | `scripts/n6_monitor.py` |
| Entry points | `发车N6.bat` / `暂停N6.bat` / `查看N6.bat` (project root and Desktop), `scripts/n6_launch.vbs`, `run.ps1 n6` / `run.ps1 n6-monitor` |
| Output | `runs/n6_coverage_diffusion/` |

## Protocol

- Groups: `a` (ACT) arms `tgt5s` / `tgt5f` / `cov13`; `b` (diffusion) arms `d8` / `d24` reusing the
  N5 nested prefixes over the frozen N5 bundle. Optimizer seeds 4101/4102 (a) and 4201/4202 (b).
- 41 nodes: one CPU audit, 10 training runs (6 ACT + 4 diffusion), 10 fitting probes, 20 evaluations.
- 1000 updates per student; checkpoint interval 1000 (each student keeps `step_000000` and
  `step_001000`, which is all the probes and evaluations read).
- Evaluation seeds: group a 82040-82051 (7 conditions x 12 = 84 episodes per checkpoint),
  group b 85000-85019 (home x 20). Both ranges were audited free against every prior `jobs.json`
  and the expert seed list.
- Group a evaluates the seven conditions home, target_x_p020, target_y_m020, object_x_p020,
  object_y_m020, joint_x_p020, joint_y_m020. Group b evaluates home with the `diffusion` variant.
- Budget: 8 cumulative active hours, 3 h per training run, 1 h per evaluation node, disk guard
  20 GiB (Diffusion checkpoints are about 1 GiB each).
- Diffusion status is not claimed to be tuned: the architecture template is the historical
  `work/models/so100-pusht-diffusion/config.json`, refitted on this project's own statistics, and
  the evaluation backend's 100-step DDPM constraint is enforced at construction time.

## Parallel schedule

Unchanged from N5: audit, training and fitting probes are strictly serial on the GPU; evaluation
nodes carry no cross-dependencies and run up to `eval_workers = 2` concurrently while the GPU
slot pipelines the next training. The scheduler is the same pure function, covered by tests.

## Operations

Start/resume: double-click `发车N6.bat` (Desktop copy exists). Pause: `暂停N6.bat`. Monitor:
`查看N6.bat`; Q closes only the monitor. `run.ps1 n6-monitor --snapshot` prints the full view.

The vbs -> run.ps1 chain is session independent; closing the IDE or chat does not affect a launched
run. Verify liveness with `runs/n6_coverage_diffusion/heartbeat.json` plus `.runtime/campaign.lock`,
never with GPU utilisation sampling.

## Pause and recovery

- Resume first checks the lock, then frozen config/code/resources/input identity (including both
  bundles and every referenced cache file), then every live child's pid and creation time, then the
  cumulative budget, then storage. Only afterwards may it clear STOP.
- Committed nodes are verified once and never re-executed. Training pauses at an optimizer boundary
  and checkpoints; evaluation stops after the current episode.
- A second launch while the coordinator is alive is rejected by the project lock. Unclean
  coordinator death charges the unaccounted interval; a surviving child blocks restart.
- A group-a eval node decodes nothing but ACT; a group-b node loads the Diffusion checkpoint into
  `backend.paths["diffusion"]` (the verified `student_eval.evaluate` hard-codes the `act` slot, which
  is why the coordinator carries its own wrapper). Checkpoint hashes are re-verified before load.

## Acceptance

- Prepare: three arm bundles built from the expert dataset (52 / 40 / 20 train episodes,
  13 / 5 / 5 cells), cache files created or reused by source hash, `arm_*.json` receipts written.
- Preflight PASS: 41 nodes, arm sizes 52/40/20/24/8, 1008 + 160 planned episodes, disjoint seed
  ranges audited clean.
- Unit tests: 16 new N6 tests PASS; full suite 112 tests OK (5 pre-existing opt-in skips).
- Engineering rehearsal COMPLETE: 9/9 nodes, all seven gates PASS, 230 s wall clock, with the
  coordinator observed running one training plus two evaluations concurrently. The rehearsal
  exercised the full chain for both groups: ACT train -> fit -> seven-condition evaluation
  (home, target_x_p020, target_y_m020, object_x_p020, object_y_m020, joint_x_p020, joint_y_m020)
  and Diffusion train -> fit -> home evaluation. Per-condition rows are present in the committed
  `summary.csv`, which is what the TUI's group-a panel reads.
- Measured rehearsal costs used for budgeting: Diffusion training with probe about 30 s per two
  updates plus warm-up, Diffusion evaluation about 40 s per episode for one 1000-step rollout,
  ACT seven-condition evaluation about 20 s per node at one episode per condition. Scaled to the
  registered run this keeps the estimate near five hours, within the eight-hour cap.
  **Corrected 2026-09-18: this per-episode figure is invalid** - the rehearsal episodes were capped
  well below 1000 steps, so it measured mostly fixed overhead. See the addendum at the end of this
  file for the measured 1000-step cost and what it did to the registered budgets.
- Defects found and fixed during rehearsal, all in new N6 code:
  1. Diffusion config must be loaded through `PreTrainedConfig.from_pretrained`; the template's
     `type` discriminator makes `DiffusionConfig.from_pretrained` raise a decoding error.
  2. `DiffusionPolicy.predict_action_chunk` reads an internal observation queue that only
     `select_action` populates, so the fitting probe uses `diffusion.generate_actions` on an
     explicitly stacked batch and compares the first `n_action_steps` of the demonstrator chunk.
  3. The stacking helper must use the full preprocessor key names
     (`observation.images.cam_top` / `_side`), not the short cache keys.
  4. The fitting node must build a `DiffusionBatchDataset` (two-frame observations) for group b;
     the ACT single-frame dataset trips the `n_obs_steps` assertion inside `generate_actions`.

Full N6 runtime is not measured yet. Eight hours is a stop budget, not a promised completion time.

## Addendum 2026-09-18 - group-b budget defect, and the batched continuation

Formal N6 outcome, read from `runs/n6_coverage_diffusion`: prepare, all training and all fitting
nodes PASS; 12/12 group-a (ACT) evaluation nodes PASS; 0/8 group-b (Diffusion) evaluation nodes
complete. `heartbeat.json` ends `status FAILED, stage eval_b_d8_4201_initial, exit 1,
used_seconds 9404.6` of the 28800 s cap.

Measured cost that the budgeting bullet above got wrong: one batch-1 group-b episode at the formal
`max_steps 1000` runs 293 s p50 on this GPU (`runs/n6b_diffusion_eval` watch output), so a 20-episode
node needs about 98 min - more than the `eval_hours: 1` per-node cap registered in `configs/n6.json`.
`run_jobs` raises `Paused` when a node's remaining budget cannot hold another episode; that path exits
non-zero, the coordinator records the node as FAILED, and the remaining nodes of the campaign are
never launched. The defect is therefore structural (budget basis), not a training or data fault, and
the negative result stands: as registered, group b could not finish.

The frozen run cannot be re-budgeted: `manifest.json` embeds config, resource and source hashes, and
`code_fingerprint()` hashes `src/**/*.py` plus `scripts/*.ps1`, so changing the cap or adding a
campaign branch to `run.ps1` would invalidate identities that group A already committed. The
continuation therefore runs under new identities that reuse group A's checkpoints read-only:

- `scripts/n6b_diffusion_eval.py` + `configs/n6b.json` -> `runs/n6b_diffusion_eval`: the same
  evaluation, batch 1, correct per-node budget. Used to measure the true episode cost; now superseded.
- `scripts/n6c_batched_eval.py` + `configs/n6c.json` -> `runs/n6c_batched_eval_b10`: the same 20
  episodes per node, driven B at a time in lockstep.

Why batching works: the 100 denoising steps operate on a `[B,16,2]` action tensor, so wall time is
kernel-launch latency, not arithmetic. Measured scaling curve (`reports/n6c_equivalence_20260918/n6b_batch_probe.json`, same
checkpoint, 3 repeats, forward calls only): median 1.773 s at B=16, 2.163 s at B=32 and 3.047 s at
B=64, i.e. 0.111 -> 0.068 -> 0.048 s per episode as B grows while VRAM stays near 1.1 GiB - the cost
curve is nearly flat. In the live run, one lockstep tick covering 10 envs costs 0.346 s, i.e.
0.035 s per env-step against 0.294 s implied by the measured batch-1 episode (293 s / 1000 steps):
about 8x. A 20-episode node is now ~11.5 min.

Equivalence evidence (`scripts/n6c_ab_check.py`, `reports/n6c_equivalence_20260918/ab_b1_vs_n6b.json`,
`reports/n6c_equivalence_20260918/ab_b3_vs_n6b.json`, 3 episodes compared per pair against the committed batch-1 reference).
The limits are stated as measured, not as hoped:
- At B=1 the two implementations are *not* bit-identical. Actions agree to max |delta| 1.7e-4 and the
  block poses to max |delta dxy| 7.1e-4 m, divergence first appears at steps 30 / 36 / 37, and the
  compared span reproduces the same success count (1 of 3) with coverage means 0.3937 vs 0.3899.
  Small action differences are amplified by the chaotic PushT contact dynamics.
- At B=3 divergence starts at step 1 for one episode, max |delta action| 0.114, max |delta dxy|
  0.031 m, and one success flips (1 vs 0 of 3). Batched sampling draws noise for the whole batch, so
  an episode is a fresh realization of the same estimator rather than a replay.
- Unchanged by construction: checkpoint set and hashes, job keys, env seeds, condition set, episode
  counts, the `dxy <= 0.015 and yaw_error_deg <= 5` predicate, the per-step truth arrays, and the
  record/trace schema and gates.
Consequence for reporting: group b is quoted from one protocol only (N6c). `runs/n6b_diffusion_eval`
is kept as the batch-1 reference, and its partially committed episodes are not merged into the count.

Operational defect found on 2026-09-18: a coordinator started from a visible console window dies if
that window is closed. The child aborts inside MuJoCo's Fortran runtime
(`forrtl: error (200): program aborting due to window-CLOSE event`) and the coordinator goes with it;
the 15:12 N6c attempt lost about 5 min this way (no episode had committed). `--start-detached` now
spawns the coordinator with `DETACHED_PROCESS`, so it owns no console at all and there is no window
that can be closed; the `.vbs` launchers that previously did this with a hidden console are gone.

Second launcher defect, found on 2026-09-19 while starting N6D: the `.bat` wrappers themselves never
reached Python. They were UTF-8 files with bare LF line endings, and cmd.exe reads batch files by
byte offset, so it resumed mid-line and executed fragments of comments as commands (`'aunch' is not
recognized as an internal or external command`), while the redirect target `<run>/logs` did not
exist yet for a first-time run - so a double-click produced nothing at all and no coordinator. The
wrappers are now generated by `scripts/write_bat_launchers.py` as pure-ASCII, CRLF-only bodies; the
launcher creates `<run>/logs` before redirecting, and `--start-detached` validates the config in the
calling process and prints `RUNNING` or `NOT RUNNING` with the log tail and a non-zero exit code, so
a failed start cannot look like a success. `tests/test_bat_launchers.py` enforces all of it.

Second stop, same day, different cause: at 16:20 the formal run ended on node
`eval_b_d24_4201_final` with exit 1 and no episode committed for that node, after nodes 1-4 (all four
`d8` cells) had already PASSed 20/20. `stack expects each tensor to be equal size, but got [10, 5] at
entry 0 and [9, 5] at entry 1` - the batching wrapper fed the policy only the unfinished episodes, so
the batch shrank as soon as an episode succeeded, and the Diffusion policy's observation queues are
built for the batch size of their first call. This is a defect in the new wrapper, not in a
checkpoint, the environment, the seeds or the budget; it surfaced on `d24` because that arm is the
better-trained one and finished episodes early inside the first batch. The fix feeds all B slots on
every tick, repeating the last observation of finished slots and discarding their actions, so the
batch dimension is constant for the whole rollout while each episode still records only its own
steps. Verification and the protocol split it leaves between nodes 1-4 and 5-8 are recorded in
`reports/n6c_fix_20260918/README.md`; the run was then resumed from the last PASSed node.

Live monitoring: `scripts/n6c_monitor.py` is a separate read-only reader, following the project's
one-pipeline-script-plus-one-monitor convention (`docs/OPS_PIPELINE_PROFILE.md`). Open it with
`监控N6C.bat`, or print one plain frame with
`python -B scripts/n6c_batched_eval.py`'s companion `python -B scripts/n6c_monitor.py --snapshot`
(the interactive loop also degrades to a single frame when stdin is not a tty). It reads
`heartbeat.json`, per-node `progress.json` / `gate.json` / `elapsed.json` and `episodes/`, and never
writes under `runs/`, never signals a process and never touches `STOP`. State reads survive the
brief Windows sharing window by keeping the previous frame and counting retries in the footer, so a
transient refresh can no longer take the monitor window down; that duplication is also why the
monitor's own `--watch` loop was deleted from `scripts/n6c_batched_eval.py`. `查看N6C.bat` prints one
JSON snapshot from the pipeline script; `暂停N6C.bat` writes the shared `STOP` marker, effective at
the next batch boundary. For FAILED or PAUSED status the header also carries the exit code and the
tail of that node's child log, so the window itself states why a run stopped.

Entry points: `scripts/run.ps1` now carries `n6c` and `n6c-monitor` branches, added only after
group b completed - they change `code_fingerprint()`, which hashes `scripts/*.ps1`, so adding them
earlier would have invalidated the live N6c manifest. That fingerprint change permanently closes
resumability of every run whose manifest embeds an older value (`runs/n6_coverage_diffusion`,
`runs/n6b_diffusion_eval`, `runs/n6c_batched_eval_b10`); all three are terminal by design, and their
committed artifacts do not depend on it. `scripts/n6_monitor.py` still defaults to the group-a run,
which is the correct home for the seven-condition contrast; group b reads from its own monitor.
Verified after the change: `run.ps1 n6c-monitor --snapshot` renders the completed eight-node frame,
`run.ps1 n6c --status` reports `nodes 8, complete 8, episodes_done 160, episodes_expected 160`.

## Addendum 2026-09-18 (later) - group b COMPLETE

`runs/n6c_batched_eval_b10` reached `COMPLETE` at 17:31:58 local: 8/8 nodes PASS, 160/160 episodes
committed, 160 valid, `errors` empty in every gate, and the raw episode records recounted
independently against each gate agree exactly. Per-node wall time 656-732 s (10.9-12.2 min) under
the constant-batch path; total charged budget 5749.9 s of the 8 h cap.

Measured group-b home cells (successes / 20): `d8` final 1 and 0, `d8` initial 0 and 0, `d24` final
1 and 1, `d24` initial 0 and 0 - 3 of 160 overall. The N5 ACT anchor on the same condition at the
same demo counts, from `runs/n5_dose_response` (40 episodes per cell): 8 demos final 6/40 and 8/40,
24 demos final 6/40 and 4/40, and every initial-checkpoint anchor cell 0/40.

Every committed cell across all three sources - 84 group-a condition cells, 8 group-b home cells and
16 anchor cells - classifies as `evidence_below_threshold` against the registered `tau` of 0.8,
which means each cell's Wilson 95% upper bound lies under the capability bar. No threshold, seed or
episode count was adjusted to obtain any of these numbers.

Consolidated report with all tables: `reports/n6_consolidated_20260918/report.md`, generated by
`scripts/n6_report_a_b.py` from the three run directories only.

Interpretation limits, stated as narrowly as the data allows: trained checkpoints sit above their
initial-checkpoint controls (3 versus 0 successes) but the counts are too small for that to be more
than directional; Diffusion shows no advantage over the ACT anchor at equal demo count, and with 20
episodes per cell against the anchor's 40 the intervals overlap, so "worse" is not established
either - only "not better, and not separable at this sample size".

## N6D - high-power group-b identity (launched 2026-09-19, in progress)

Purpose: make the Diffusion-versus-ACT contrast resolvable instead of merely narrow. Wilson 95% on
the observed 5% Diffusion rate gives an upper bound of 0.236 at 20 episodes, 0.122 at 80 and 0.102
at 150; the N5 ACT anchor at 8 demos sits at 6/40 and 8/40 (interval lower bounds 0.071 and 0.105).
150 episodes per cell is therefore the smallest registered size that separates a true 5% rate from
the stronger ACT cell and narrows the weaker one to "very likely lower".

`configs/n6d_highpower.json` registers: identity `n6d-highpower-group-b-home-150ep`, four `final`
nodes (`d8`/`d24` x 4201/4202), 150 episodes per cell, 1000 steps, batch 10, `node_hours` 2 and
`total_hours` 8 against a 6.1 h estimate from the 36.6 s/episode measured today, and the episode
seed window 86000-86149. That window is new: `validate()` refuses any seed base other than the
registered 85000 unless the config carries a `seed_audit` of committed ranges and the new window is
disjoint from all of them, so N6D cannot quietly re-read the 85000-85019 cells that N6b and N6c
already committed. Initial-checkpoint controls are reused from `runs/n6c_batched_eval_b10` instead
of being re-run, which is what keeps the run inside one budget.

Unchanged from N6c: the same evaluator code and its node identity fields, the same frozen N6
group-b checkpoints with their hashes re-verified before load, the home condition, the
`dxy <= 0.015 and yaw_error_deg <= 5` predicate, and the record, trace and gate schema - so N6D
gates are auditable by the same `verify_records`.

Entry points: `scripts/run.ps1 n6d --preflight` (read-only) and `scripts/run.ps1 n6d --launch`, or
`发车N6D.bat`, which calls `--start-detached` so the coordinator owns no console and survives the
launcher window closing. Watch it with `监控N6D.bat` or `scripts/run.ps1 n6d-monitor --snapshot`
(`--run runs/n6d_highpower_b10` for the monitor script directly). Pause is the shared `STOP` marker
(`暂停N6D.bat`, which writes the same shared marker as `暂停N6C.bat`), honoured at the next batch boundary.

Launched 2026-09-19 08:39 through the fixed wrapper: `LAUNCH OK`, coordinator pid reported on screen,
first node `eval_b_d8_4201_final` at 15 batches x 10 episodes with the monitor projecting about
81 min per node and an ETA near 14:00 local; GPU sits at 95 % with a thermal flag.

Standing constraints for this run: a formal launch still needs an explicit user instruction, and
`src/**/*.py` plus `scripts/*.ps1` must not be edited while it is live, because they feed
`code_fingerprint()` which the manifest embeds at launch. `scripts/n6c_batched_eval.py` itself is
outside the fingerprint and may be repaired mid-run if needed, as it was today.

Test coverage added with this preparation (`tests/test_n6c_batched.py`, 12 tests, full suite 124 OK
with 4 pre-existing opt-in skips): the constant-batch rollout invariant that caused the 16:20 stop,
that finished slots stop being stepped and recorded, batched records still satisfy
`spatial.workflow.check_arrays`, the seed-audit disjointness and cell-shape refusals, and three
monitor regressions - a missing manifest must degrade to a waiting frame (it used to raise
`TypeError: 'str' object is not callable` and close the window), an in-flight node with no
`progress.json` must still count toward the ETA, and an unknown rate must read as "measuring"
rather than "finished".

## N6E - prepared ACT anchor extension at equal n (validated, NOT launched)

Purpose: N6D lifts the Diffusion side to 150 episodes per final cell while the N5 ACT anchor stays
at 40, which leaves the weaker anchor cell (6/40) inseparable from a low Diffusion rate. N6E measures
the same N5 ACT checkpoints, same home condition, same batch-1 protocol, at 150 episodes per cell so
both sides of the contrast carry equal n. Pooling the new 150 with the existing 40 is deliberately
not done: different seed windows are different cells and are reported separately.

`configs/n6e_highpower.json` registers identity `n6e-highpower-act-anchor-home-150ep`,
`source_run` `runs/n5_dose_response`, `checkpoint_dir` `train_{arm}_{seed}`, node ids
`eval_e_{arm}_{seed}_{role}`, four `final` cells, 1000 steps, episode seeds 87000-87149,
`workers` 1, `node_hours` 1 and `total_hours` 3 against a ~1.2 h estimate (ACT costs about 7 s per
1000-step episode, measured from the committed group-a summaries). Its `seed_audit` must also list
the N6D window 86000-86149, because that range is being consumed right now.

Implementation reuses the existing evaluation-only runner rather than adding a third coordinator:
`validate()` is now a per-schema pin table (`n6b-diffusion-eval-v1` keeps its 20-episode diffusion
cells exactly as registered; `n6e-act-eval-v1` pins policy/mode `act`, seeds 3101/3102, home, 1000
steps and a 21-500 episode cell), `plan()` takes the checkpoint directory template, node prefix and
roles from the config, and the seed-window audit plus the detached launcher are shared with the
batched runner. The measurement itself is still `n6_pipeline.evaluate_student`, i.e. the same
single-episode path that produced the original anchor, so no new rollout code enters the comparison.

Pre-flight verified read-only: `verdict PASS`, 4 nodes, 600 planned episodes, seed window
87000-87149, `formal_launch false`, and no `runs/n6e_highpower_b11` directory was created.

Available now: `发车N6E.bat`, or
`python -B scripts/n6b_diffusion_eval.py --config configs/n6e_highpower.json --run runs/n6e_highpower_b11 --preflight`.
The `run.ps1 n6e` / `n6e-monitor` branches are postponed until N6D completes: they edit
`scripts/*.ps1`, which feeds `code_fingerprint()` and is embedded in the live N6D manifest. That is
not hypothetical - adding them today did change the fingerprint and made the running campaign
unresumable, and they were removed again; `code_fingerprint()` now equals the manifest value and the
run remains resumable. N6E must not be started while N6D holds the GPU: the campaign is serial by
design.

## N6F - prepared training-budget control (validated, NOT launched)

Question it answers: is the group-b Diffusion result an architecture finding, or an artifact of the
registered 1000-update recipe? Nothing may be claimed about Diffusion-versus-ACT in this study until
the undertraining explanation is ruled out, and the negative result currently stands on 1000-update
checkpoints only.

Reuse, not a third implementation: training calls `n6_diffusion.train_diffusion` - the function the
N6 campaign itself used - with `arm_members()` taken from `runs/n6_coverage_diffusion/manifest.json`,
so the member split, bundle hash and hyper-recipe are the frozen ones and only `updates` changes.
Evaluation calls `n6c_batched_eval.evaluate_batched`, so records, traces, predicates and gates stay
byte-compatible with N6C/N6D.

Paired by design, not independent cells. N6F's evaluation re-uses the N6D episode seed window
86000-86149, so every 4000-update episode is paired with the 1000-update episode that started from
the identical environment initial state and only the checkpoint differs. To keep that honest,
`assert_seed_window_free` now allows an overlapping window only when the config names the run it
pairs with, starts at that run's audited base, stays inside the audited range (a rehearsal may
shrink it) and states a `pairing_reason`; an undeclared overlap is still refused, and N6F
additionally requires the paired manifest to register the same condition and the same
`eval_count`. `tests/test_n6c_batched.py` pins all of those branches.

Cost anchors, both from committed receipts rather than rehearsals:
`runs/n6_coverage_diffusion/train_b_d24_4201/elapsed.json` records 679.0 s for the registered 1000
updates, i.e. 0.679 s per update, and the batched evaluation measures 36.6-40 s per home episode.
Four nodes (`train_b_d24_4201_u4000` -> `eval_f_d24_4201_u4000`, then seed 4202) therefore cost
about 45 min of training plus about 100 min of evaluation per cell, an estimated 4.6 h against the
registered 8 h cap, which `assert_budgets` re-derives with 25 % headroom before anything starts.

Pre-registered decision rule, written into `configs/n6f_d4000.json` before the run: if the
4000-update cells lift home success clearly above the paired N6D cells, the group-b negative result
was a training-budget artifact and the architecture claim must be withdrawn; if they do not, the
undertraining explanation is ruled out and the finding stands on the registered recipe. Either
outcome is reported as measured, with no post-hoc change of thresholds, seeds or episode counts.

Entry points now: `python -B scripts/n6f_train_eval.py --preflight` (verified read-only: 4 nodes,
300 planned episodes, `estimated_wall_hours 4.56`, `formal_launch false`, and no
`runs/n6f_d4000_b10` directory created), `--start-detached`, `发车N6F.bat`, `监控N6F.bat`, plus
`--status` and `--rehearsal` for a small under-`.runtime` dry run. It must not start while N6D or
N6E holds the GPU: the campaign is serial, and `--start-detached` would also refuse on disk space.

Monitor support for a mixed plan: `scripts/n6c_monitor.py` now reads node kinds from the manifest,
renders training rows from the node heartbeat (`1500/4000 upd`, status, elapsed) instead of episode
bars, counts `trains n/m`, and prices the ETA for unfinished training nodes with the config's own
`seconds_per_update`. The charged-budget readout is also live now: `state.json` only accumulates
`used_seconds` when a node is reconciled, so the monitor adds the running interval instead of
showing `0.00/8h` for the whole first node.

## Chained run of 2026-09-19 - N6E complete, N6F resumed after a defect of mine

N6E finished at 15:46 with all four ACT cells PASS at 150 episodes each, which is what makes the
group-b comparison resolvable. Each cell excludes the episodes that already start inside the goal
(1 per ACT cell, 2 per Diffusion cell), so the denominators are 149 and 148:

| cell | successes / valid | rate | Wilson 95 |
|---|---|---|---|
| ACT d8 3101 final | 19/149 | 0.128 | 0.083 - 0.191 |
| ACT d8 3102 final | 17/149 | 0.114 | 0.072 - 0.175 |
| ACT d24 3101 final | 37/149 | 0.248 | 0.186 - 0.323 |
| ACT d24 3102 final | 38/149 | 0.255 | 0.192 - 0.331 |
| Diffusion d8 4201 final | 8/148 | 0.054 | 0.028 - 0.103 |
| Diffusion d8 4202 final | 7/148 | 0.047 | 0.023 - 0.094 |
| Diffusion d24 4201 final | 4/148 | 0.027 | 0.011 - 0.067 |
| Diffusion d24 4202 final | 4/148 | 0.027 | 0.011 - 0.067 |

Pooled at equal n: **ACT 111/596 = 18.6 % [15.7, 22.0]** against
**Diffusion 23/592 = 3.9 % [2.6, 5.8]** - the intervals no longer overlap, so the earlier
"not better and not separable" statement is replaced by a separable difference in favour of ACT.
It is still not a paired test: the two families use different episode seed ranges
(3101/3102 vs 4201/4202) and different samplers (batch-1 ACT against batched Diffusion), so only
the marginal rates are compared. Two further observations stand as measured: the ACT dose-response
increases with demos as registered, while the Diffusion dose-response is **inverted** (24 demos
scores below 8 demos), and the capability bar `tau = 0.8` remains excluded for both families - the
highest upper bound anywhere in this table is 0.331.

N6F then started automatically and its first training node completed all 4000 updates in 1997.6 s
(0.50 s per update, faster than the 0.679 s anchor taken from the N6 receipt), reaching
`validation_l1 = 0.18`. It was nevertheless recorded as FAILED, and the cause was mine: my
`node_done()` judged training nodes on `terminal.json['total_updates']`, a key `train_diffusion`
only writes into `heartbeat.json`, so a genuinely complete node could never be recognised and the
coordinator fell through to its failure branch; the chain then stopped, as designed, on a status no
failure had earned. `terminal.json` was corrected to require `status == COMPLETE`, `trained is True`
and the update count from either key name, the monitor's training detection was given the same rule
through one shared helper, and the regression test is now built from the real receipt rather than an
invented one - the previous test asserted my own wrong keys, which is why it passed while the run
failed.

Resumed at 18:01 through `run.ps1 n6f --start-detached`: the completed training node is skipped
(`trains_complete 1`), and `eval_f_d24_4201_u4000` is evaluating its 150 paired episodes at about
0.38 s per tick over 15 batches. Remaining work is one training node and two evaluation cells,
charged 2105 s of the 8 h cap so far. The chain was re-armed with
`--sequence n6d,n6e,n6f --confirm n6e,n6f` and is now waiting on N6F; both earlier stages are
judged complete from their committed gates.

## Staged chain - armed and re-armed 2026-09-19

`scripts/n6_chain.py --sequence n6d,n6e,n6f --confirm n6e,n6f` is running (pid recorded in the
receipt). N6D is the stage already executing; N6E and N6F are authorised cold starts, so the
operator does not have to launch them.

A hand-off happens only when the finished stage is clean: status `COMPLETE`, every registered node
`PASS`, and no short cell - evaluation nodes are judged by their gate against the registered
episode count, training nodes by `terminal.json` reaching the registered update count. The chain
stops and exits non-zero on a `STOP` marker, a FAILED/PAUSED/budget status, a missing PASS gate, a
short cell, a heartbeat older than 30 minutes (a dead coordinator still reporting RUNNING), a GPU
that is still busy, or free disk below the next stage's `min_free_gib`. The first stage of the
sequence can never be (re)started by the chain - `authorize` is false for it - and launching any
later stage requires naming it in `--confirm`.

Each launch goes through the same `--start-detached` path a human uses, so identity drift,
ProjectLock, budget feasibility and the seed-window audit stay enforced by the runners; the chain
writes no campaign state, only its own log. Artifacts: `.runtime/n6_chain.log` (decision receipt,
one JSON line each) and `.runtime/n6_chain_<stamp>.log` (its stdout). The chain does not survive a
reboot; re-entry is exactly the command above and is safe to re-run, because completed nodes are
skipped by the runners themselves.

## Third launcher defect - an escaped newline inside the generator (found 2026-09-19)

`scripts/write_bat_launchers.py` built the N6F monitor body with a single backslash:
`'--run runs\n6f_d4000_b10'`. Python read `\n` as a newline, so the written batch file carried

```
"...python.exe" -B scripts\n6c_monitor.py --run runs
6f_d4000_b10 2> ".runtime\n6f_monitor_err.txt"
```

Double-clicking it opened a monitor for a directory called `runs`, then tried to execute
`6f_d4000_b10 2> ...` as a command. Nothing about the campaign was at fault, and the earlier
`test_monitors_are_read_only_wrappers` list simply did not include the N6F monitor, so the suite
stayed green over a broken wrapper.

Two mechanics now close that class rather than a note in this file:

- the generator calls `validate_body` before writing, and refuses any body line that does not
  start with a token `cmd.exe` can execute;
- `tests/test_bat_launchers.py` checks every generated wrapper's line shape, and checks each
  monitor's `--run runs\<name>` names a directory that actually exists. A body line beginning
  with `6f_d4000_b10` now fails both.

## Post-N6F evidence packages - code prepared 2026-09-19, not launched

The plan in `plans/20260919_post_n6f_handoff/` asks for reconciliation work that must not touch
the GPU or a run directory. Three CPU-only scripts implement it, sharing `scripts/pf_evidence.py`
(no torch import, no lock, writes only into an explicitly chosen output directory):

| package | command | deliverables |
|---|---|---|
| PF-1 ledger | `python -B scripts/pf1_ledger.py` | `EVIDENCE_LEDGER.csv`, `PROTOCOL_DIFFERENCES.md`, `VERIFICATION.json`, `RETENTION_INVENTORY.json`, `LABEL_ARTIFACTS.json` |
| PF-2 paired contrast | `python -B scripts/pf2_paired.py` | `paired_budget_contrasts.csv`, `paired_validity_audit.json`, `N6F_INTERPRETATION.md` |
| PF-3 contract audit | `python -B scripts/pf3_contract.py` | `LATER_PATH_CONTRACT_AUDIT.json`, `LATER_PATH_CONTRACT_AUDIT.md` |

Default output is `reports/post_n6f_<today>/`, and an existing package is never rewritten: a rerun
needs `--out`. Double-click wrappers are `分析PF1证据台账.bat`, `分析PF2配对分析.bat`,
`分析PF3契约审计.bat`; none of them can pass `--start-detached`, `--launch`, `--pause`,
`--overwrite` or `--allow-partial`, which `tests/test_bat_launchers.py` enforces.

Guards that carry meaning, not just hygiene:

- PF-1 walks every run directory, including the ones whose registration lives in `stage_plan` or
  in no manifest at all, and lists evidence directories the registered plan never names. Its
  acceptance test is that per-run record counts equal the counts on disk exactly.
- PF-2 refuses any cell without a `PASS` gate unless `--allow-partial` is passed, and then routes
  the output to `.runtime/pf2_partial/` instead of a deliverable directory, labels it
  `PROVISIONAL`, and prints which registered cells it did not analyse.
- PF-3 recomputes every recorded outcome from its own trace arrays and exits non-zero when a
  record and its arrays disagree.

Rehearsal of 2026-09-19 (into `.runtime/pf{1,2,3}_rehearsal/`, so no deliverable was published):

- PF-1 reconciled **33,733 episode records across 209 nodes with zero per-run drift**, flagged 4
  label artifacts (all four N6E B11 cells report `scope=n6b_diffusion_eval` while every committed
  record is `act_a0`), and marked the eight never-finished group-b cells of the original N6 parent
  as partial and excluded from rate claims.
- PF-3 recomputed 136 episodes across 17 nodes: geometry, predicate, episode-end, constant-batch
  and checkpoint-presence all clean; batch size 10 everywhere; no record key is shared between the
  N6D and N6F cells.
- PF-2 on the one N6F cell that had finished by then (d24 / seed 4201, same 86000-86149 window as
  N6D): **148 matched valid pairs, 4/148 to 6/148, paired risk difference +0.0135, exact McNemar
  p=0.727, 95% interval -0.441 to +0.468, minimum detectable difference at 80% power +0.0884**.
  Twelve of twelve initial states compared straight from the traces were identical, so the pairing
  is verified rather than assumed; inference noise remains unmatched.

That last line is the reason the pre-registered N6F `decision_rule` in `configs/n6f_d4000.json`
cannot be honoured as written, and `N6F_INTERPRETATION.md` withdraws its negative branch: a design
that only detects about +9 points cannot rule out undertraining when the observed change is +1.4
points, and the 4000-update run also changes the cosine denominator (`scripts/n6_diffusion.py:140`,
learning-rate multiplier 0.0000 versus 0.9507 at step 999). The frozen config and manifest are left
untouched; the correction lives here and in the generated interpretation.

## N7 - the matched-reset ACT anchor (prepared 2026-09-19, awaiting arming)

Option A of the post-N6F plan, chosen by the user. `configs/n7_act_paired.json` re-measures the
same four N5 ACT checkpoints that N6E already measured, this time on **window 86000-86149**: the
window N6D and N6F used. Four cells, `eval_g_d8_3101_final`, `eval_g_d8_3102_final`,
`eval_g_d24_3101_final`, `eval_g_d24_3102_final`, 150 episodes each, serial `act_a0`, no training.
Measured price is 6.4 s per episode from N6E B11 (3841.8 s / 600), so about **65 minutes** against a
2 h cap, and `assert_budget_feasible` demands the registered 1.25x headroom, which 2 h covers.

What it buys: the ACT-versus-Diffusion contrast stops being two unpaired marginals measured on
different resets and becomes a per-seed paired comparison. What it still cannot buy, written into
the config itself: it does not separate policy architecture from normalisation, observation
history, action horizon or training recipe; it is two training runs per arm; and the N6E cells on
87000-87149 stay a separate measurement that must never be pooled with these.

`assert_seed_window_free` accepts this overlap only because the config declares
`paired_with: runs/n6d_highpower_b10`, names the identical window in `seed_audit` and carries a
`pairing_reason`; the audit also records that N6F shares the window, so these cells are matched
against N6F as well.

### The chain had to stop using scripts/run.ps1

`code_fingerprint()` hashes `src/**/*.py` plus `scripts/*.ps1` (`src/spatial/runtime.py:22`), so
adding an `n7` branch to `scripts/run.ps1` while N6F is live would drift the identity N6F froze in
its manifest. `scripts/n6_chain.py` therefore launches the runner directly with `-u -B` plus an
environment copied from the double-click wrappers' isolation block, and
`tests/test_n6_chain.py` parses `scripts/write_bat_launchers.py` and fails if the two ever
disagree. Human paths, unchanged: `发车N7.bat`, `监控N7.bat`, `链式N6F接N7.bat`.

### Two defects this preparation removed

- `node_entry` judged a training node by `terminal.json['total_updates']`, the key that only
  `heartbeat.json` carries - the same wrong-read that had already mis-failed one N6F node. It now
  shares `n6c_monitor.node_done_train`, which accepts either key and also requires
  `status=COMPLETE` and `trained`. Left unfixed, the chain would have read N6F's completion as
  "COMPLETE but these nodes have no PASS gate" and refused to hand off at all.
- A transient refusal (previous stage's GPU memory still draining, its lock released a second
  later, disk still freeing) returned a hard stop, so a one-second race at 22:00 would have ended
  the night with nothing running. `launch_stage` now returns `{ok, retry, detail}` and
  `wait_for_stage` retries a retryable refusal up to `--launch-attempts` times, 180 s apart. A
  config the runner rejects is still a hard refusal, because that cannot fix itself.

Four mutations were applied to `scripts/n6_chain.py` and reverted, each to prove a test can fail:
restoring the `total_updates` read, routing the launch back through `run.ps1`, turning the busy-GPU
refusal into a hard stop, and dropping `HF_HUB_CACHE` from the isolation copy. All four went red;
the unmutated control stayed green and the file was restored byte-identical.

### Arming it

```
python -B scripts/n6_chain.py --detach --sequence n6f,n7 --confirm n7
```

The first stage of a sequence can never be started or restarted by the driver, so this only waits
for N6F to close cleanly and then starts N7 on N6F's own verdict. A pause, a failure, a short cell
or a stale heartbeat stops the hand-off instead of continuing over it. Note that the chain armed
at 18:02 is still alive with the old code in memory: when N6F completes it will log a false
`n6f: stopped - COMPLETE but these nodes have no PASS gate: [train_b_d24_4201_u4000,
train_b_d24_4202_u4000]` line and exit non-zero. That line is the old defect being reported by the
old process, not a new failure, and it does not affect the run - read the newer chain's log.

## Review round 2 - the analysis layer was wrong in four places (2026-09-19 late)

`plans/20260919_n6f_complete_n7_ready/` reviewed the PF code written earlier the same evening.
Four of its five findings were confirmed against code and data, one partly, and all were fixed.

| finding | verification | outcome |
|---|---|---|
| F1 paired standard error missing a `/ sqrt(n)`, and a Wald interval labelled Miettinen | recomputed from the real 148 pairs: vector reference SE 0.0191435 versus 0.2321022 produced, **ratio 12.12 against sqrt(148) = 12.17** | confirmed. Fixed; the n-1 convention is now named and the word Miettinen is gone. A conservative Clopper-Pearson endpoint interval was added for the boundary |
| F2 "exact paired power" modelled the two discordant cells as independent binomials | model wrong in principle; the impossible mass at `gain + loss > n` measured **0.0 to eight decimals** at our parameters | model replaced by the trinomial matched-pair enumeration. The single post-hoc MDE is gone; precision is now a table over assumed reverse-discordance rates, and the reviewer's stronger point stands: post-hoc precision cannot certify a null |
| F3 pairing acceptance too permissive | duplicate reset seed kept the first row silently; condition mismatches were filtered; one analysed PASS cell could look final while a registered cell was omitted | strict now: `PairedDesignError` on duplicate seeds, mixed conditions, non-identical reset sets, short cells and missing gates; cell completeness and whole-scope completeness are separate labels |
| F4 provenance | `code_scope` returned the **same digest for a manifest without code and for an empty dict**; older runs keep config and code under `identity.*` while the code read the mutable `config_path`; N6F was pinned `formal_running` after its COMPLETE terminal | code identity returns `NO_CODE_IDENTITY` instead of a fabricated hash, embedded configs are preferred with the source recorded, and role plus state are derived from receipts |
| F5 audit and report overreach | the audited action array is an **absolute planar target in metres** (-0.137 to 0.377, matching `ee_xy`), not a normalised delta; PF-2 could not share PF-1's package directory, which the write-once check proved | action contract is now shape, dtype, finiteness and a reported span; each stage owns a subdirectory of one `reports/post_n6f_final_v2_<date>/` package with a derived `INDEX.md`. Two sub-points were wrong: `--limit 0` audits every record, not a sample, and the noise claim is fixed the other way - see below |

The noise claim: an earlier revision of this runbook and of PF-2 asserted that inference noise could
not be matched because episodes end at different steps. That was inferred from differing record keys,
which only encode the checkpoint hash. What is actually established is the seeding rule
(`scripts/n6c_batched_eval.py` seeds once per batch from `min(inference_seed)` and feeds every slot
each tick), from which the streams coincide per batch group and call index until a batch's call
counts diverge. Whether they coincide for these two cells needs a replay, so PF-2 now prints
`NOT REPLAY-VERIFIED` instead of picking a side.

Corrected N6F numbers, both optimizer seeds, on matched resets (the earlier seed-4201-only rehearsal
was incomplete evidence and is superseded):

| seed | 1000 updates | 4000 updates | gain / loss | exact McNemar | Wald 95% | Clopper-Pearson bound 95% |
|---|---|---|---|---|---|---|
| 4201 | 4/148 | 6/148 | 5 / 3 | p=0.72656 | -0.024007 to +0.051034 | -0.047035 to +0.072877 |
| 4202 | 4/148 | 18/148 | 15 / 1 | p=0.00052 | +0.043690 to +0.145499 | +0.020774 to +0.161479 |

Taken from `paired_budget_contrasts.csv` in the rehearsal output, not retyped from a screen. The
conservative interval contains the Wald interval in both rows, which is the behaviour it claims.

Twelve mutations of the repaired code were applied and reverted to prove the new tests can fail: the
omitted `/n`, an independent-binomial power, an inverted Clopper-Pearson branch, three loosened
pairing acceptance checks, a defaulted-up unknown role, the `[-1,1]` action bound, a sampled audit
reporting itself as full, a freeze allowed after outcomes, a tampered matrix trusted, and a Holm
family sized wrong. Every one went red, the unmutated control stayed green, and all five sources
were restored byte-identical.

## N7 design frozen before any outcome exists

`scripts/pf4_n7_matrix.py --freeze` wrote
`reports/post_n6f_final_v2_20260920/pf4/N7_CONTRAST_MATRIX.json`: twelve comparisons - eight
same-update ACT-versus-Diffusion pairs (four per dose, Holm across eight) and four explicitly
budget-mismatched pairs at dose 24 (Holm across four), matched on the initial simulator state read
from the traces and never on optimizer-seed equality, with the N6E 87000 cells quarantined as a
sensitivity check. The file records `n7_episode_records_present: 0` at freeze time, which is what
makes "designed before inspection" checkable rather than asserted, and `--analyze` refuses to run
against a matrix that no longer hashes to itself. Freezing was done deliberately before the launch
the user reserved, because freezing after N7 runs would destroy the property; the N7 run itself and
every report remain unstarted and require the user's launch.

Launch wrappers added: `分析PF4冻结N7设计.bat`, `分析PF4配对结果.bat`. Existing wrappers now write
into `pf1/`, `pf2/`, `pf3/` of one package instead of colliding.

## Launch attempt exposed two more, and the verifier was shouting again (2026-09-20)

The authorised N7 start failed twice before reaching the GPU. Both failures were real gaps that
every earlier check had passed over: `formal_run_path` refused `runs/n7_act_paired` because
`n6b_diffusion_eval` passes its own prefix tuple `('n6b','n6e')` rather than the module default, so
the runner that serves N7 had never been told N7 exists. A test that exercised only the default
argument could not see that. Each runner now declares `FORMAL_PREFIXES` once and
`tests/test_n6c_batched.py` walks `n6_chain.STAGES`, imports the script named for each stage and
asserts that runner's own list accepts that run path. Fixed in `d112a1e5a`. Nothing was launched:
both attempts were refused before a coordinator existed, and `runs/n7_act_paired` holds only an empty
`logs/` from the refused start - no manifest, no state, no records.

The CPU stages, run once authorised, then exposed a second instrument error of exactly the familiar
kind. PF-1's verifier reported 78 of 133 nodes as mismatched. Two causes, both mine:

- it compared episode counts against gates that hold no evaluation totals at all - the earliest
  campaign's expert-collection gate reports `attempted/accepted/learnability_validated`;
- it required one record per reset seed, but older cells legitimately evaluate four policies on one
  reset (240 records over 20 resets), and even the 2026-09-19 N6A cells revisit each seed across
  seven conditions.

Both are fixed by comparing only where the gate carries the evaluation schema, and by testing
uniqueness of the real slot identity `(variant, condition, seed, repeat)`. Regenerated over the run
that produced them, minutes later in the same session and never cited: **102 comparable nodes, zero
mismatches**, with the 31 not comparable listed by reason (29 no gate, 2 different schema). The
earlier `post_n6f_final_v2_20260920` package is left in place with a `SUPERSEDED.md` naming the
defect, because an evidence package that quietly disappears cannot be audited. Its frozen contrast
matrix was copied byte-identically into v3 (sha256 prefix `aac76482cf01bb07` in both), so the
freezing act is still described by its own original record.

The precision table gained a `power_comes_from` field after the full run showed negative entries: at
an assumed reverse-discordance rate high enough, the two-sided test already reaches 80 per cent
power on the loss side before any gain exists, which says nothing about what the design could detect
as an improvement. Those rows are now labelled as such instead of reading as thresholds.

Final N6F evidence, both seeds, complete and non-provisional, in
`reports/post_n6f_final_v3_20260920/`:

| seed | 1000u | 4000u | gain / loss | exact McNemar | Wald 95% | CP bound 95% |
|---|---|---|---|---|---|---|
| 4201 | 4/148 | 6/148 | 5 / 3 | 0.72656 | -0.024007 to +0.051034 | -0.047035 to +0.072877 |
| 4202 | 4/148 | 18/148 | 15 / 1 | 0.00052 | +0.043690 to +0.145499 | +0.020774 to +0.161479 |

PF-3 recomputed 1660 of 1660 committed episodes in its four audited runs with zero predicate,
geometry, episode-end, batch-field or checkpoint-presence failures, and four label conflicts listed
(the N6E B11 scope field). 61 PF tests and 45 chain/launcher/batched-runner tests pass.

## The launchers were fixed to be unable to fail silently (2026-09-20)

The reported symptom was "I cannot start N7". The first fix pass had only corrected one of the two
guards that touch a run name: `execute()` used the calling runner's prefixes, but the shared
`start_detached()` re-resolved the path against `n6c_batched_eval`'s own default list, so the N7
start died again after leaving the batch file. `start_detached` now refuses to run when its caller
does not pass `prefixes`, each runner passes its own `FORMAL_PREFIXES`, and a test asserts that no
call site can inherit the default again. Dropping `prefixes=` from one call site turns the suite
red; the file was restored byte-identical afterwards.

The launch wrappers themselves changed shape, because the real complaint was invisibility rather
than a wrong byte: each one now prints the interpreter, command and attempt-log path, writes the
runner's own `--preflight` into `.runtime/launch_<stage>.log`, shows it with `type`, and stops
before `--start-detached` if the preflight is not clean. A dismissed window no longer erases the
diagnosis. `tests/test_bat_launchers.py` requires the preflight line to precede the launch line and
rejects a wrapper that dropped the log, reading the interpreter lines rather than raw string offsets
- the first version of that test was itself fooled by the explanatory comment block.

## The interpreter was the real cause, and the start check was too weak to see it (2026-09-20)

With the prefix guards aligned, the N7 start reached the GPU and died on the first import:
`ModuleNotFoundError: No module named 'lerobot'`. Only the lerobot virtualenv interpreter has that
package on this box - verified directly, both interpreters, with and without `PYTHONNOUSERSITE`. The
chain had been building its command from `sys.executable`, i.e. whichever python happened to run it,
while every batch file names the venv interpreter. Same command line, different python, invisible
difference.

`scripts/write_bat_launchers.py` now declares `INTERPRETER` once and the chain imports it, so a
wrapper and a chained start cannot drift apart; the module's file writing moved into `write_all()`
behind a main guard so importing it is side-effect free. `tests/test_n6_chain.py` asserts the chain's
interpreter exists, matches each launcher's own line, and equals the generator's constant.

The second defect was in the confirmation, not the launch. `start_detached` treated *any* existing
`heartbeat.json` as proof the coordinator was alive, so after the interpreter death it printed
`RUNNING status=FAILED` and exited zero. It now compares the heartbeat against the timestamp taken
before spawning and requires the status to be live, through `fresh_heartbeat` and `heartbeat_alive`,
both tested. A start that is not a start now exits non-zero with the coordinator log tail.

N7 is running as of 12:49 with the venv interpreter: coordinator pid 18932, `eval_g_d8_3101_final`
first, four cells at 150 resets on 86000-86149, 2 h cap. The one cell that died earlier died before
writing a single episode, so no scientific record was lost; the run directory and its coordinator
logs are kept as history of the two launch defects.

## N7 is closed, and what it said (2026-09-20)

`runs/n7_act_paired` reached `COMPLETE` at 05:55 UTC with 4/4 gates PASS, 150 records committed and
148 valid per cell: ACT d8 22 and 19, ACT d24 35 and 39 successes out of 148. The frozen PF-4 matrix
then ran, and all twelve declared comparisons came back on the same direction: on matched simulator
resets the ACT checkpoints succeeded more often than every 1000-update Diffusion checkpoint and every
4000-update one, with 148 matched pairs each and exact McNemar p from 2.8e-09 to 0.035 (Holm within
the 8-comparison same-update family and the 4-comparison budget-mismatched family). The smallest
margin was +0.074 (ACT d8 seed 3102 against Diffusion d8 seed 4201, Holm p=0.035); the largest was
+0.236. Nothing was selected out: the row that flatters Diffusion most is in the table.

This is a matched-reset comparison, not an architecture-controlled one - see the limitations frozen
in the matrix before the outcomes existed. `reports/post_n7_final_v4_20260920_160235/` is the
package; its PF-4 CSV and report reproduce byte-for-byte from `scripts/pf4_n7_matrix.py --analyze`.

Two things had to be true before those numbers could be quoted, and neither was free. The analyzer
resolved a frozen label by splitting on the first slash and reading node tokens by position, so
`runs/n7_act_paired/eval_g_d8_3101_final` became run `runs` and seed `g` and `--analyze` raised
before producing a single comparison; cells are now resolved from the matrix's own registered
arm/seed/update fields. And the conservative Clopper-Pearson endpoint interval had been computing
each marginal at alpha=0.05 while claiming at least 95 per cent joint coverage - the union bound over
two such marginals only guarantees 90. Each marginal is now taken at alpha_total/2 = 0.025, which
delivers the stated coverage, and the v4 `METHOD_CORRECTIONS.md` records the before/after interval
for both N6F cells. Point estimates, Wald intervals, p-values and Holm adjustments did not move.

## N8: separating the schedule from the budget, and widening n=2

N6F changed two things at once - gradient steps and, because the cosine denominator is
`updates - warmup`, the shape of the learning-rate curve - so its result cannot say which did the
work. And every conclusion in the N6 line rests on two trained checkpoints per arm. N8 addresses
both, on the same d24 arm, the same `home` condition and the same 86000-86149 window, and it is built
to be launched but not launched: it was frozen with every wrapper on disk and no run directory, and N8-A was then launched on 2026-09-20 17:30 local (`runs/n8a_schedule_isolated_b10`), with the chain armed to continue into N8-B 1000u and N8-B 4000u.

- `configs/n8a_schedule_isolated.json` (schema `n8-schedule-train-eval-v1`): 1000 updates, cosine
  normalised over 4000, the two existing optimizer seeds. It re-trains the N6D cells' recipe with the
  denominator as its only registered change, and refuses any config that also moves `updates` or the
  seeds. `scripts/n6_diffusion.py` grew `schedule_updates` (default `None` = the historical coupling)
  and a module-level `lr_multiplier`, so the curve is testable without a GPU and the terminal receipt
  records the denominator it actually trained under.
- `configs/n8b_replicate_1000u.json` and `n8b_replicate_4000u.json` (schema
  `n8-replicate-train-eval-v1`): four new optimizer seeds 4301-4304 at each training length, each
  paired with the run that committed its window (N6D for 1000, N6F for 4000 - enforced by
  `WINDOW_OWNERS`). The pins refuse reused seeds and a bent schedule in opposite directions to N8-A's.
- Node names carry the schema (`u1000s4000`, `r1000`, `r4000`) and the eval prefix (`eval_h_`,
  `eval_i_`) so an N8 cell can never be mistaken for a committed one in the ledger. N6F's own names
  were left exactly as they were, because they sit inside a frozen run identity.

Cost from the registered measurements, not from a rehearsal: N8-A 3.55 h, N8-B 1000u 7.11 h, N8-B
4000u 9.37 h - about 20 h of serial GPU for all three. Budgets carry the same 1.25 headroom rule, and
each config's `cost_anchors` states the arithmetic it was sized from.

`reports/n8b_frozen_design_20260920/pf4/N8B_CONTRAST_MATRIX.json` is frozen now, while no N8-B
episode record exists: sixteen cross-seed comparisons, eight new-1000u-against-N6D and eight
new-4000u-against-N6F, Holm within each family of eight, all matched on initial simulator state and
never on optimizer seed (4301-4304 identify independent runs from 4201-4202). Its `--freeze` refused
nothing at the time and would refuse now: the payload records `records_present: 0` and the hash
detects any later edit. The within-seed 1000-versus-4000 difference of those same four runs is
deliberately absent - it is PF-2's pre-declared contrast, and repeating it here would test the same
eight cells twice under two different corrections.

Launching: `发车N8A.bat`, `发车N8B1000.bat`, `发车N8B4000.bat`, each monitored by its `监控` twin, or
`链式N8全序.bat` to run N7 (already complete, so it only has to read as done) then all three in order.
Afterwards: `分析PF2N8A调度隔离.bat`, `分析PF2N8B同种子配对.bat` and `分析PF4N8B跨种子.bat`.

Pause and recovery: `暂停N8A.bat`, `暂停N8B1000.bat` and `暂停N8B4000.bat` write the one shared `STOP`
marker, which the running stage honours at its next work unit - training at an optimizer boundary
after saving a checkpoint, evaluation after the batch in flight - so nothing is killed and a
requested pause loses no work. Start the same stage again with its `发车` launcher: the coordinator
re-checks the lock, the frozen identity, live children, the cumulative budget and free disk, only
then clears `STOP`, then skips every node whose receipt or gate is already committed, continues a
training node from its newest checkpoint (`train_state.json`) and re-uses the evaluation episodes
already on disk. A power cut or a killed process is the harder case: the newest checkpoint is the
last periodic one (`checkpoint_every` 1000 for N8-A and N8-B 1000u, 2000 for N8-B 4000u), so at most
that many updates are replayed deterministically, and the elapsed time is still charged to the
budget. The chain stops on a pause and is re-armed with `--confirm`, never continuing over it. Until
2026-09-20 the only pause wrapper on disk was `暂停N6C.bat` while the monitor footer printed
`暂停N6D.bat`, a file nobody had; every stage the chain may start now has its own wrapper, generated
from one table and checked against `n6_chain.STAGES` by `tests/test_bat_launchers.py`.

The launch path itself changed shape twice this week. `formal_run_path` compared the first
underscore-delimited token against a list of stage names, which no N8 name can satisfy (`n8a_...` is
not `n8`), and it now matches on prefix the way the monitor and the chain registry already did. The
wrapper and monitor coverage tests no longer carry hand-written file lists: they walk
`write_bat_launchers.FILES` and `n6_chain.STAGES`, compare each generated file's bytes against its
generator, and refuse a registered stage that has no launcher or monitor - a gap that had already let
one broken wrapper through while the suite reported green.
