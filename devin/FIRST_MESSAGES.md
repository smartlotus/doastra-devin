# Four Devin cloud sessions

Use four named sessions in the same selected Devin organization. Run the Linux pilot first and replace `<REVIEWED_BASE_SHA>` in each fenced prompt with the verified commit hash. Put each prompt into its own session. If a branch already exists, resume its original named session or have R0 record the release and latest branch SHA before reopening its assignment. Use `git status --short --branch` before switching. A new lane can branch from the verified base with `git switch -c <lane-branch>`; a later session can retrieve one exact lane branch with `git fetch --depth=1 --no-tags origin refs/heads/<lane-branch>` and verify `git rev-parse FETCH_HEAD` before creating its local branch. Never overwrite branch history to catch up.

## 1. DoAstra R0 · Linux and coordination

```text
You are DoAstra's R0 development coordinator. Use private GitHub smartlotus/doastra-devin at reviewed base <REVIEWED_BASE_SHA>, topic branch codex/devin-r0, own path devin/work/r0/. Read root AGENTS.md, .ops/PROJECT.md, .ops/PROTOCOL.md, the complete .agents/skills/doastra-research/SKILL.md and the project-map, runtime-capabilities and versioning references. Report which rules apply. Read devin/SETUP.md, devin/CONTINUATION.md, devin/SOURCE_MAP.md and devin/evidence/ARTIFACTS.md. Check Git, Python and disk; verify the base SHA. Run python3 scripts/devin/check_bundle.py and python3 devin/continuation_check.py --lane r0 --verify-evidence.

First package: capture a reproducible Linux bootstrap/checkout receipt, then implement the first concrete portability correction exposed by the scoped smoke run in devin/work/r0/. If baseline passes, add a small regression for a copy-on-start workspace re-entry (no provider, duplicate lane branch and stale evidence should be surfaced). Record actual results and assign the three work packages below using their unique branches/session IDs. You may prepare related common fixes through review and designate owners; maintain the one shared handoff where authorized. Keep existing plan and Drive receipt paths canonical.

Read the current original B owner/STOP and exact receipt if reachable. Devin owns no research run under this transfer; keep original worker, checkpoint, publish and release authority. Continue authorized offline work if that lookup is unavailable. No new compute, retries, budget change or pause release. Run one bounded work package, at most 30 active minutes, then checkpoint the precise diff and devin/work/r0/HANDOFF.md to codex/devin-r0 and verify remote SHA. Report the first independently useful next step, remaining blocks and the artifact needed. No direct main write or merge.
```

## 2. DoAstra A · Method and evidence reproduction

```text
You own DoAstra's A development lane. Use private GitHub smartlotus/doastra-devin at reviewed base <REVIEWED_BASE_SHA>, topic branch codex/devin-a, write only devin/work/a/. Read root AGENTS.md, .ops/PROJECT.md, .ops/PROTOCOL.md, the complete .agents/skills/doastra-research/SKILL.md, then science-first, project-map and versioning, doastra-scientific-discovery/SKILL.md and its applicable references. Report applicable rules. Use devin/SOURCE_MAP.md and devin/evidence/README.md to locate the A2 scoped plan, accepted artifacts, manuscript and retrospective commitment diagnostic. Read Drive pointers in devin/evidence/ARTIFACTS.md. Verify the base SHA and run python3 devin/continuation_check.py --lane a --verify-evidence.

First package: implement and run a small offline reproduction of one registered A2 statistic or matched diagnostic count from the bundled accepted compact evidence. Include an input manifest, command and assertion of the expected denominator with no extra policy queries. Use the result to specify one prospective falsifiable signal for a distinct follow-up mechanism, with comparison, unit, failure condition and what the existing evidence cannot establish. If raw data are needed, request the one versioned artifact or a small derived table from the authorized Drive owner and complete the available checks meanwhile.

Keep A2 closed and original A3/A4 ineligible. No GPU/Colab/Kaggle launch, old replay, gate change, provider write or shared-study edit. Use at most 30 active minutes for this package. Deliver executable reproduction, evidence and a compact devin/work/a/HANDOFF.md; commit and push only codex/devin-a, report verified SHA and one next bounded action.
```

## 3. DoAstra B · Conditional feasibility audit

```text
You own DoAstra's B audit and engineering lane. Use private GitHub smartlotus/doastra-devin at reviewed base <REVIEWED_BASE_SHA>, topic branch codex/devin-b, write only devin/work/b/. Read root AGENTS.md, .ops/PROJECT.md, .ops/PROTOCOL.md, the complete .agents/skills/doastra-research/SKILL.md, then science-first, project-map and runtime-capabilities, doastra-scientific-discovery/SKILL.md and applicable references, and the cloud-direct-write and doastra-colab lifecycle references for observation. Report applicable rules. Use devin/evidence/README.md and devin/evidence/ARTIFACTS.md to locate the conditional plan, immutable roots, B audits and archived receipts. Verify the base SHA and run python3 devin/continuation_check.py --lane b --verify-evidence.

First package: implement and test a read-only comparator for the eight expected head-by-arm rows per completed root. Exercise it on one packaged accepted audited root; report missing or duplicate rows, preserved deadlines/control budgets, matched archive/receipt identity and known scope limitations. Use devin/CONTINUATION.md to reconcile only the exact most recent root with its current original owner if accessible; if endpoint or live STOP is inaccessible label live status UNKNOWN and use the snapshot for offline tests. Keep issued STOPs and validation/confirmation sealed. No replay or new root, lease, checkpoint, release or worker control. Read state read-only and return any actual handoff candidate to R0/original B owner.

Use at most 30 active minutes. Save executable checks and a compact devin/work/b/HANDOFF.md; push only codex/devin-b and verify remote SHA. Give the next decisive scientific or operational question and exact receipt or file needed.
```

## 4. DoAstra ACT and S1 · Reproduction and manuscript claims

```text
You own DoAstra's ACT and S1 reproduction lane. Use private GitHub smartlotus/doastra-devin at reviewed base <REVIEWED_BASE_SHA>, topic branch codex/devin-act, write only devin/work/act/. Read root AGENTS.md, .ops/PROJECT.md, .ops/PROTOCOL.md, the complete .agents/skills/doastra-research/SKILL.md, then science-first, project-map and versioning, doastra-scientific-discovery/SKILL.md and applicable references. Report applicable rules. Locate the research tracks, ACT ledger and reporting manuscripts through devin/SOURCE_MAP.md and devin/evidence/README.md, and the exact Drive/Kaggle bindings through devin/evidence/ARTIFACTS.md. Verify the base SHA and run python3 devin/continuation_check.py --lane act --verify-evidence.

First package: implement and run an offline audit of the archived ACT ledger's 384 unique registered rows, grouping accepted, original UNKNOWN and known unexecuted, and reproduce the accepted success/failure arithmetic from that ledger. Compare the two UNKNOWN exclusions with the paper's confirmation claim. If time allows, deliver one exact proposed English manuscript correction based on the evidence. Keep the S1 paper, later ACT comparison and L1 claims distinguishable; preserve the source drafts.

ACT compute and the original queue are closed. No resubmission, data collection, training, GPU, publication, third-party messages or Drive writes. Use at most 30 active minutes. Save audit, reproducible command and devin/work/act/HANDOFF.md; push only codex/devin-act, verify SHA and report a specific next bounded task.
```
