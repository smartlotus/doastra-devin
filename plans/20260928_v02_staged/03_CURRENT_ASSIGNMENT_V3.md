# Stage03 Current Assignment — Corrected PushT V3

Date:2026-09-28. Planning update after Stage02/04 delivery.
Only write under doastraforgpt. Do not access doastra or modify read-only LeRobot dependencies.
Preserve other Agents' edits and historical artifacts. New plans, PASS tests and prepared launch files are not user execution instructions. No process control is performed by this planning update.
Read fresh runtime identity before action; timestamps below are snapshots, not persistent process truth.

## Review disposition

Stage02 evidence: reports/l1_repair_20260928T1323Z/.
29 focused tests passed; related combined report94 passed/1 skipped. These are executor receipts reviewed here, not newly rerun tests.
Current source has preprocess_once: raw batch -> optional augmentation -> pre -> forward. Legacy shared source was preserved.
Accept Stage02 as an implementation/CPU milestone, NOT an end-to-end execution acceptance.

V1 six models: P-RETIRE for augmentation efficacy; KEEP historical records.
V2 validation-best proposal: remains blocked; do not launch it.
V3: corrected numerical contract, exact24-ID fitted state/action stats, final step005000 retained.
Digest:554a84961a4d81f1e629ada4a06776c5a42da566d3a9ab93605edf8db26a2283.
Prepared run:runs/l1_visual_shift_554a84961a4d/.
No scientific V3 results are established by Stage02.

## Step1 — CPU readiness closure, no new broad audit

Owner:PushT executor.
1. Check V3 source/config/digest still match Stage02; investigate only changed dependencies.
2. Reserve optimizer seeds4407/4408/4409 and proposed evaluation windows150600–150899 against current named sources. Record exact window per pair and overlap coverage in SEED_WINDOW_AUDIT.json. A proposed range is not certified unused.
3. Reconcile old V1 operations and actual GPU ownership with its runtime owner. At22:12 the old eval_all and its child were still present. Do not hot-edit, preempt, or launch V3 concurrently. Do not continue old evaluations solely because a historical plan says finish them.
4. Refresh cost forecast from completed V1 receipts while distinguishing the defective old pipeline from corrected V3 throughput. Stage02's10.75h is a projection, not measurement of the repaired model.
5. Preserve known20 pre-existing N9 test failures as disclosed; determine whether any failing dependency is actually reused by V3. An affected failure must be resolved or explicitly demonstrated inapplicable before readiness. Do not rerun unrelated N9 rollouts or silence failures.
6. Verify exact24-ID statistics receipt, final-checkpoint resolver, augmentation RNG persistence, global ledger, source freeze and authorization binding.
7. Remove the invalid example command 'python -B tests\\..\\' from the new operator handoff; do not execute it.

Outputs in a NEW reports/l1_visual_shift_v3_readiness_<timestamp>/:
READINESS.md, SEED_WINDOW_AUDIT.json, COST_FORECAST.json, SOURCE_ALIGNMENT.json, RUNTIME_HANDOFF.md.
Do not overwrite Stage02 reports.

## Step2 — Proposed first real action: charged timing prefixes

Requires explicit authorization for timing_prefix, or an existing full-pilot instruction actually applicable to this V3 identity. Do not manufacture LAUNCH_AUTHORIZATION_V3.json from this plan.
Preferred next user action: authorize only the first C/T pair's100-update prefixes, within the same24h pilot cap. This validates corrected real-model behavior before paying for all six jobs.

Verified implemented direct entry:
python -B scripts/l1_visual_shift_v3_operations.py --start --prefix-only
Use the project's designated interpreter/environment. The Stage02 command table ambiguously describes passing Prefix through the launch BAT; verify actual CLI/BAT wiring before presenting a double-click prefix command.

Requirements:
- Keep updates/schedule denominator5000 from step0; prefix counts inside the final training.
- Use real corrected preprocessing for image/state/action, finite loss/gradients and correct shapes.
- Save full optimizer/scheduler/sampler/global and augmentation RNG state.
- Verify pause/resume at supported boundaries in this NEW run, not the old V1 or N9.
- Record C/T initial equality, matched sample indices and independent augmentation RNG.
- Do not judge augmentation efficacy from prefix loss or tune based on it.
- No extra full rollout matrix is introduced as a smoke test.

Outputs:PREFIX_ACCEPTANCE.json, measured timing/cost update, resume evidence and any real-path limitation.
If a scientific/numerical defect is found, stop; preserve prefix evidence, classify the repair and create a new identity when required. No patching a live frozen job.

## Step3 — Full corrected pilot only after readiness and launch scope

If prefix succeeds and forecast fits, propose the full remaining V3 run. If the user already authorized full_pilot for this identity, continue within that scope; otherwise wait for that instruction.
Six models C/T x4407/4408/4409,5000steps,final checkpoint;5 conditions;100 attempts/cell;3000 total.
Cap24active hours including prefixes/retries/overhead; one GPU/render workload.
Prepared entries:
Launch_L1_VisualShift_V3.bat
Resume_L1_VisualShift_V3.bat
Pause_L1_VisualShift_V3.bat
Status_L1_VisualShift_V3.bat
Recheck existence and commands before handoff. No V1/V2 weight reuse or mixed-version comparator.

## Step4 — Frozen analysis

Use03_PUSHT_EXECUTION_AND_ANALYSIS.md for count/identity checks, paired effects and outcomes.
Original screens unchanged: complete matrix;>=80valid/cell;mean shifted gain>=5pp;>=2positive pairs;mean home gain>=0;cost within cap.
Report all absolute rates and three seed effects; this is one historical dataset, not independent-data confirmation.
A positive result permits Stage06 confirmation design, not automatic confirmation. Negative or technical outcomes remain distinct.

## Copy-paste assignment

Read this file and03_PUSHT_EXECUTION_AND_ANALYSIS.md. Stage02 is complete; finish Step1 CPU readiness without repeating the broad audit. Preserve active old owners. Prepare exact prefix/full commands. Execute Step2 or3 only under applicable user scope; no source/config/authorization file itself grants permission. Return readiness, remaining blocker and exact run identity. Do not start CubePlace.
