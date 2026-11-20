# DoAstra Devin handoff

## Current direction: paper sprint (2026-11-20)

The user closed the earlier research lines and started a 12-week sprint toward one SCI journal paper on whether visuomotor imitation policies follow a displaced goal. A local architect session designated by the user owns [the plan](../sprint/PLAN.md), [the protocol](../sprint/PROTOCOL.md) and [the status board](../sprint/STATUS.md), and reviews every delivery. Read [the sprint overview](../sprint/README.md) first.

| Lane | Scope | Compute |
|---|---|---|
| R0 | Coordinator: accepts, merges and dispatches work packages by fixed rules and escalates to the user. [Handbook](../sprint/COORDINATOR.md) | None |
| EVID | Figures and tables from existing evidence, provenance of earlier results, verified related work. [Brief](../sprint/lanes/evid/BRIEF.md) | CPU |
| PUB | Diagnosis and remedy fine-tuning on the public PushT benchmark. [Brief](../sprint/lanes/pub/BRIEF.md) | Colab, 45 units |
| ARM | Re-evaluation, baselines and remedies on the SO100 MuJoCo arm. [Brief](../sprint/lanes/arm/BRIEF.md) | Colab, 110 units |
| PAPER | Manuscript, independent review and reproduction package, executed by the EVID and PUB sessions. [Brief](../sprint/lanes/paper/BRIEF.md) | CPU |

User authorization of 2026-11-20: the sprint advances automatically until the full delivery exists or a human decision is needed. The coordinator may keep its own wake-up, message the three lane sessions, merge accepted pull requests and commit the sprint state to `main`. The PUB and ARM lanes may run the experiments in their briefs on Colab within these caps. The authorization covers simulation only. Lines A, B and ACT, the conditional B pilot with its sealed roots 004–008, SmolVLA, π0, CubePlace and Can are closed; the scheduled wake-up stays disabled. The original Windows owners hold no sprint work and should stay idle so that they do not draw on the same Colab balance.

## Record before the sprint

The sections below are the handoff as of the cloud migration. They locate historical evidence and no longer assign work.

This is the shared development handoff for the private `smartlotus/doastra-devin` repository. Start with the root `AGENTS.md` and [portable protocol](PROTOCOL.md). The original project, frozen source identities, and live run owners remain in `smartlotus/doastraforgpt` and its existing runtime and private artifact storage. Devin R0 maintains this handoff after checking the original owner's evidence. A separate Devin worktree has no authority over the original runtime.

The initial transfer opens Linux development, evidence verification and offline reproduction. Research execution in the migrated sessions is held pending a separately documented delegation of an exact work package, budget, provider identity, and writer. Preserve every existing scope-specific STOP or pause; carry forward missing status as `UNKNOWN`. The original B owner remains responsible for the active conditional contrast and any authorized continuation.

| Work | Initial facts and usable entry |
|---|---|
| A | A2 completed all eight scoped Kaggle shards with evidence-limited results. A3/A4 failed original admission. The completed retrospective CPU analysis covered 34 matched six-control pairs. Use [the A evidence group](../devin/evidence/README.md) for statistics and candidate design. |
| B | The original B handoff names `coordinator/codex-b-resume-20261117` on `codex/ab-b-bottleneck-20261111`. Its 2026-11-20 04:33:46Z observation records 16 of 64 rows independently audited from the first two roots. The packaged 04:39:44Z capture records root 3 dispatched under the original guard, with terminal state unknown at capture. The 04:59:55Z guard closeout records root 3 complete, full-byte Drive archive acceptance and a detailed release receipt. Root 3 awaits independent audit. Obtain current owner and STOP status before interpreting live progress. [Root 3 closeout observation](../devin/evidence/b_runtime/ROOT_03_CLOSEOUT_OBSERVATION.json) Devin work remains within offline development and read-only reconciliation. [Original handover](../reports/ab_b/B02b/near_goal_intervention/prospective/CONDITIONAL_HANDOVER_001.md) · [Original handoff receipt](../reports/ab_b/B02b/OPS_HANDOFF_069.json) · [Packaged evidence](../devin/evidence/README.md) |
| ACT | 382 accepted, two original UNKNOWN, zero known unexecuted. Registered confirmation remains unavailable with those two missing outcomes. Use the [ACT evidence index](../devin/evidence/README.md). |
| Papers and recovery | The 2026-09-22 S1 manuscript and the later ACT comparison remain distinct from the active L1 program. The recovery measurement package and synthetic scorer evidence support a separate reproduction task. Follow the [source map](../devin/SOURCE_MAP.md) and [evidence index](../devin/evidence/README.md). |

Open the [four Devin conversations](../devin/FIRST_MESSAGES.md) after the [GitHub and Linux setup](../devin/SETUP.md). For a session returning from idle or a cloud job already in flight, start from the [continuation procedure](../devin/CONTINUATION.md). The [optional cloud wake-up](../devin/SCHEDULE.md) starts disabled.
