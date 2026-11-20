# D1 Technical Adjudication — CubePlace deep-band arm (Stage04 C01a)

TASK_ID: L1-A00-C/C01 · Owner: CubePlace Stage04 executor · Date: 2026-09-28
Takeover snapshot: 2026-09-28 20:4x–21:2x (+08), git HEAD `08854a2b1`, branch `codex/manipulation-sampling-execution`.
Task sheet: `plans/20260928_v02_staged/04_CUBEPLACE_TECHNICAL_REPAIR.md`. Protocol reference: `extensions/manipulation_lab/plans/20260928_d1_deepline/D1_PREREGISTRATION.md` (sha256 `919c95f0f788bc2c…`).

## Headline

**Pool 1 has produced zero trained policies, and that is not six trained-policy failures.**
Every one of the 19 recorded candidate attempts died before an optimizer step, before a run
directory existed, and — for 18 of them — before the dataset was opened. Two distinct technical
defects are responsible, and only one of them has been fixed so far.

| | Defect | Status at takeover | Effect |
|---|---|---|---|
| DT-01 | Doubled `d1_` pool prefix in the config/run path templates | **Fixed by another agent** at 16:43:18 (`af0a02b90`) | 18 attempts, no data loading, no run identity |
| DT-02 | Cross-track exclusive-render contention exhausting a 240-retry budget, then recorded as a candidate failure | **Active and unrepaired** | 1 candidate already dropped (881001), a second in progress (881011) |
| DT-03 | Diagnostic reader path missing the pool component | Active, not yet reached | Would make the dx gate permanently `pending_analysis` |
| DT-04 | Subprocess return codes for evaluation/diagnostics never checked | Active, not yet reached | Silent partial delivery |
| DT-05 | Home successes counted from whatever directories exist | Active, not yet reached | Partial or failed evaluation read as a scientific 0/4 |
| DT-06 | `clear_stale_lock()` deletes locks it cannot identify | Active, latent | Can remove a live or malformed worker lock |
| DT-07 | Loss window rows renumbered, discarding real step values | Active, latent | Disables the completeness guard in `plateau_window_mean` |

DT-03 … DT-07 sit on the not-yet-reached part of the path: nothing has been delivered, so the
diagnostic, evaluation and window code has never executed for D1. They are proven by source
reading and by the tests in this delivery, not by observed D1 output. That distinction is stated
wherever it applies.

One nuance about DT-02, because it changes what a relaunch would mean: the screening guard is
`if not (run_dir / "checkpoints/step_001000").exists()` (`:115`), and no such directory exists for
any candidate. So 881001 is dropped **by this launch**, not permanently — a later launch re-attempts
it. What is being lost per cycle is roughly three hours of wall clock and the meaning of the
`pool_verdict` record, not the candidate itself.

## 1. Registered candidate set and what actually ran

From `scripts/run_d1_deepline_arm_20260928.py` lines 29-34 (the registration is code, not a
separate manifest):

- pool `d1_pool1`: 881001, 881011, 881021, 881031, 881041, 881051
- pool `d1_pool2`: 882001, 882011, 882021, 882031, 882041, 882051
- dataset `datasets/m1_research_20260925_001` (162 MB, present), home resets 880300-880303,
  rule v3, 10000 updates, `max_seconds` 2700.
- 12 frozen configs exist: `configs/d1_pool{1,2}_seed88{1,2}xxx_20260928_001.json`. Every one
  matches the preregistration recipe (checked field by field, see `SOURCE_ALIGNMENT.csv`).
- `configs/d1_monitor_spec_20260928_001.json` registers the same 12 training run paths.

Executed state at takeover (all verified by directory enumeration, not by reports):

- `runs/training/` contains **no** `d1_*` directory of any kind (48 entries, none matching).
- `runs/evaluation/` contains no `d1*` directory.
- `reports/d1_deepline_20260928/` contains only `d1_pool1/DECISION_LOG.json`.
- `.runtime/d1/` is empty: no STOP marker was set by anyone.
- Pool 2 has never been launched.

Attempt count: `DECISION_LOG.json` holds 26 entries — 4 `pool_start`, 19 `screen_error`,
3 `pool_verdict`. Grouping on `pool_start` gives the four launches in `ATTEMPT_LEDGER.csv`.

## 2. Failure stage per attempt

The stage is established from the source ordering, not guessed from the log text.

**Launches 1-3, all six seeds each (18 attempts) — before data loading.**
The CLI reads the config first: `src/manipulation_lab/__main__.py:195`
`c, dataset = read_json(inside(args.config)), args.dataset`. `storage.read_json` is the call that
raised `FileNotFoundError` (the captured stderr tail `", encoding, errors,` is that function's
`read_text(encoding="utf-8-sig")` frame). Nothing after it ran: not `TrainSpec(**c)` (line 196),
not `learning.train()` (line 199), so no dataset verification, no `require_dedicated_gpu`,
no `RunLock`, no `run.mkdir` (`learning.py:334`), zero updates.

**Launch 4, seed 881001 (logged 19:51) and seed 881011 (observed live) — after dataset
verification, before run-directory creation, before any update.**
`learning.train()` order is: verify dataset (`learning.py:224/248`) → `require_dedicated_gpu`
(282) → `with RunLock(run)` (301) → `preflight(render=…, scope=…)` (333) → `run.mkdir` (334).
The refusal comes from `runtime.preflight` at line 112. Therefore each of these attempts did real
CPU work (bundle verification, CUDA availability probe, source inventory) and then exited before
creating any run identity. Recorded stderr: `Blocked: Cannot establish exclusive GPU/render
ownership: unknown=[], research=[17700, 36088]`.

**Return codes: not recorded.** r1 logs only `stderr[-200:]`, so the exit code is absent from the
primary record. `screen_error` is written only when `returncode not in (0, 3)`
(`run_d1_deepline_arm_20260928.py:118`), and the captured text is an uncaught traceback, so the
code was 1 — that is an **inference**, and `ATTEMPT_LEDGER.csv` labels it as such. This is itself a
defect (DT-04: no return-code propagation into the record).

## 3. The doubled path, verified against actual filenames

The r1 template (before `af0a02b90`) composed `configs/d1_{pool_name}_seed{seed}_20260928_001.json`
while `pool_name` was already `d1_pool1`. Observed in the log:
`…/configs/d1_d1_pool1_seed881001_20260928_001.json`. Actual on disk:
`…/configs/d1_pool1_seed881001_20260928_001.json` — present, 553 bytes, valid.

Per-seed verification: all 12 doubled names in the log match their own seed and none of them
exists; all 12 single-prefix names exist. So the construction defect was uniform across the
candidates, and — important for the science — **no candidate was ever evaluated on its merits**.
The claim in `af0a02b90`'s message, "every screening failed on a missing config before any run
identity was consumed", is confirmed independently here: no `d1_*` run directory exists.

The user's caution holds in the other direction too: a single wrong path does not prove all later
attempts failed the same way. Launch 4 fails for a completely different reason (DT-02), which the
fix commit did not address.

The `d1_` prefix doubling **still exists** in the r1 evaluation path
(`run_d1_deepline_arm_20260928.py:154` and `:164` compose `d1_{pool_name}`), producing
`runs/evaluation/d1_d1_pool1_seed…_home_20260928_001`. Writer and reader there agree, so it would
not crash — it would just be invisible to the single-prefix monitor spec (CC-07).

## 4. Diagnostic writer path versus reader path (DT-03)

- `scripts/diagnose_policy_20260923.py:493-502`: `--out` is a **directory**
  (`inside(args.out); out.mkdir(parents=True, exist_ok=True)`), the payload is
  `out/TEACHER_DIAGNOSTICS.json`, and pre-existing outputs raise
  `FileExistsError("Refusing to overwrite diagnostic outputs: …")`.
- r1 writer (`:157-161`): `reports/d1_deepline_20260928/{pool_name}/TEACHER_DIAG_seed{seed}.json`
- r1 reader (`:162` → `diagnostic_gate(seed, ROOT / "reports/d1_deepline_20260928")`, `:86`):
  `reports/d1_deepline_20260928/TEACHER_DIAG_seed{seed}.json/TEACHER_DIAGNOSTICS.json`

The `{pool_name}` component is dropped on the read side. The reader therefore always returns
`{"status": "pending_analysis", "gate": None}` for D1, for every seed, forever.

Precedent confirms which side is wrong: `scripts/run_strategy_arm_20260927.py` passes the
**arm-scoped** `out_dir` it also writes into (`:170` writes `…/{arm_name}/TEACHER_DIAG…`,
`:172` reads with the same `out_dir`), and `scripts/run_a1_placement_arm_20260927.py` keeps both
at the stage level (`:175` / `:93`). D1's driver copied the pool-scoped writer with the
stage-scoped reader. Real prior artifacts confirm the directory shape:
`reports/a1_placement_20260927/TEACHER_DIAG_seed879401.json/TEACHER_DIAGNOSTICS.json`.

Consequence for the science, stated precisely: the preregistered primary gate is home-based, so a
D1 pool verdict is not mechanically blocked by DT-03. But hypothesis clause 1 in section 1 of the
preregistration ("seeds ≤0.31 at 1k pass the dx gate and reach lifted 4/4 at 10000u") is exactly
the quantity DT-03 destroys, and r1 never reads `lifted` at all. Under r1, D1 could report a
primary gate while testing only half of its own hypothesis (CC-04).

Reader shape check (why it would work once the path is right): `axis_metrics` returns a list of
rows keyed by `"axis"` with `"mae"` and `"moving_amplitude_ratio"` (`:71-96`), and
`baselines_and_offset0[partition]["policy_clipped"]` is that list (`:670-676`). So the r1 reader's
JSON navigation is correct; only the path is wrong.

## 5. Task success definition and required episode count (DT-04, DT-05)

Audit of `run_d1_deepline_arm_20260928.py:154-170` against the outcome records:

- `evaluate` and `diagnostics` results are assigned to variables and **never inspected**.
- `home_successes = sum(1 for ep in ep_dir.iterdir() if json.loads((ep/"episode.json").read_text())
  .get("success"))`. Three concrete faults:
  1. any directory counts, so a partial evaluation with 2 of 4 episodes yields a number out of 2;
  2. `storage.atomic_write` stages through `.pending-*` names (`storage.py:46`), and interrupted
     evaluations leave them behind, so `episode.json` may not exist → `FileNotFoundError` escapes
     `run_pool` and kills the whole pool with no `pool_verdict` written;
  3. no identity is checked: the episode set is not bound to this run, this checkpoint or these
     reset seeds.
- The preregistered requirement is home over reset seeds 880300-880303 — **four** planned
  attempts per delivered seed. The r1 code establishes no planned count.
- `dx`/loss proxies are not task success. `adjudication.py`'s module docstring already states the
  rule for this project: conditional test-partition passes, lift milestones and missing analyses
  are recorded but never substitute for the primary verdict. r1's verdict function does not
  implement that discipline.
- The lab already has the validator this path needs: `runner.verify_episode` (`runner.py:94-143`)
  checks the episode's `identity` against the evaluation manifest hash, the trace checksum, the
  trace schema and time alignment, **recomputes success and lifted from the raw truth arrays with
  `SuccessTracker`**, checks `termination`/`success` agreement and rejects an early timeout;
  `eval_report` (`evaluation.py:205-234`) additionally rejects any unexpected episode directory.
  r1 uses neither.

`run_home_outcome` in the new `d1_execution` module closes exactly these gaps: manifest checksum,
`purpose == "research"`, `train_step == 10000`, checkpoint path equality, the four expected reset
seeds, the exact expected `{000..003}` episode key set with no extras, and per-episode
`verify_episode`. Any shortfall raises `OutcomeIncomplete` — it never returns zero.

## 6. D1_SPEC_FROZEN.md

Absent. A bounded lookup over the task root (excluding `.venv*`) found no `*D1_SPEC*` file; a
`git log --all --name-only -- '*D1_SPEC_FROZEN*'` search found no tracked or deleted instance; the
name is referenced only at `D1_PREREGISTRATION.md:5` and `plans/LATEST.md:7`. Neighbouring stages
do have such files (`A1_SPEC_FROZEN.md`, `A2_SPEC_FROZEN.md`, `SPEC_FROZEN.md`). Absence is
recorded as absence; no substitute freeze was manufactured. Practical effect: the
preregistration alone is the frozen scientific record for D1, and it is self-consistent enough to
adjudicate against (its own table and the code agree on rule v3 and on the two windows).

## 7. Preregistration prose versus tables versus code

Reconciled in `CONTRACT_CONFLICTS.json`: CC-01 dangling spec, CC-02 "independent windows" wording
versus a second window of the same trajectory, CC-03 gate denominator shrinking under attrition,
CC-04 a positive gate claimed beside `pending_analysis`, CC-05 cost ledger / consistency
assertions / lifted rate claimed but not implemented, CC-06 `recorded_success` versus `success`,
CC-07 partially applied path fix, CC-08 cost estimate versus retry budget, CC-09 launch by an
agent shell versus the stated BAT-only entry, CC-10 stage index drift.

Boundary branches were checked numerically against `adjudication.rule_v3_verdict`: 0.31 accept,
0.3100001 pending, 0.38 pending, 0.3800001 discard, and the two calibration points 0.3007/0.3327
fall in the branches the preregistration says they should. The code matches the table; only the
prose overstates independence.

## 8. Comparison with the newer revision already implemented by another agent

`af0a02b90` (16:43:18) changed three lines of the r1 driver plus the monitor spec and appended the
three failed launch groups to the decision log. Current r1 file hash `4592bcd9f139176d…`.
Its fix is real, minimal and correct for the config/training paths — confirmed independently here
by the live child command line, which now carries the single-prefix
`--config configs/d1_pool1_seed881011_20260928_001.json`.

It did not touch: the doubled evaluation prefix (CC-07), the diagnostic reader path (DT-03),
return-code propagation (DT-04), home episode accounting (DT-05), the lock handling (DT-06), the
loss-window renumbering (DT-07), the attrition-sensitive verdict (CC-03), or the retry-budget
behaviour that is currently consuming candidates (DT-02). The commit's statement "Identities are
clean; relaunching pool 1" is accurate about identities; the relaunch itself is reported as an
observation for the user (CC-09), not judged here.

## 9. What was live during this takeover, and what was not touched

- Another agent's L1/PushT evaluation runner (pid 17700, since 16:36) and its current child
  (pid 31348, then 31784 from 21:03) hold the GPU and match `runtime.preflight`'s research keyword
  scan. This is the blocker for D1 and it is **by design** in this project: GPU work is serial.
- The D1 pool-1 driver (pid 33268 → 33720) was alive throughout. Its two child train processes
  (32284/41388 at 20:41:37) exited on their own during this session; the driver slept on.
- Not touched: no STOP file created or removed, no lock deleted, no live source edited, no process
  signalled, no pool relaunched, no pool 2 start, no existing run/checkpoint/gate/report modified.
  The only writes are the three new files of C01b and this report directory.

## 10. Status of the scientific question

Nothing in D1 has yet tested anything. No policy was trained, no home evaluation was run, no
diagnostic was produced. The correct current statement is: **D1 pool 1 is technically invalid so
far and its six registered candidates have not each received a scientific disposition.** No H8 or
C7 verdict was reopened, and no prior positive claim is reinstated by anything here.
