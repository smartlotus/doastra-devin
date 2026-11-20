# Amendment 2026-09-30 — the handoff's commit/backup prohibition is lifted

Type: decision amendment to `L1_MODEL_MASTER_20260929_V1_EVIDENCE_GATED` and its short
handoff (`CODEX_HANDOFF.txt`). Written per plan §11.5 ("改计划不等于改历史"): the original
plan and handoff texts stay byte-for-byte; this file is the governing record where they
conflict with what follows.

```text
changed_fields:
  - CODEX_HANDOFF.txt item 6 ("禁止 ... 自动 commit/clean/reset/进程控制"):
      the "自动 commit" clause is LIFTED for this research line's verified deliverables.
      Every other clause (正式采集、训练、仿真评测、GPU forward、原 D1/V3 续跑、
      重调旧门或 seed、覆盖现有修改、clean/reset、进程控制) remains in force.
  - plan §11.2 ("本次既不触发远端备份/发布，也不授权自动 commit"):
      superseded by this amendment for commit/backup only; 发布/release 仍需单独授权.
new_evidence:
  - explicit user instruction, 2026-09-30: 解除 commit 禁令，按版本策略提交并远端备份.
reason:
  - the master plan's own versioning policy (doastra-research/references/versioning.md,
    user requirement 2026-09-26) calls for timely remote backup of verified deliverables;
    the handoff prohibition was a session-scoped caution, now explicitly removed by the user.
effect_on_claims:
  - none on any scientific verdict, gate, exposure record or admission status.
  - the backup policy of versioning.md (small complete commits, precise staging, remote
    SHA verification before claiming "已上传") now governs this line's deliverables.
application_record:
  - applied immediately on 2026-09-30: local commits bc69e3fd1, f7c52870e, f839f9455
    (parallel session), aefcc1cfc (RC0 BAT entrance), f3390b124 (C01 freeze),
    ad0327966 (registry) pushed to origin/codex/manipulation-sampling-execution;
    remote SHA verified equal (ad03279669bbd73494c4954662bd9d9842d13daa).
  - this amendment itself is committed under the same lifted rule.
scope:
  - binds the L1 model master-plan line (M/C task cards) and its deliverables.
  - does not authorize: launching RC0 or C01, any training/evaluation/采集, publishing a
    release, or making any repository public.
```
