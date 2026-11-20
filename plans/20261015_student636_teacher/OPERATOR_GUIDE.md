# Student636 frozen-teacher operation

Current status (15 October 2026): the authorized two-case run is COMPLETE and independently audited. Do not launch or resume it again. The result guard retains the closed run. See `reports/student636_teacher_20261015/HANDOFF.md`; the preparation-era instructions below remain for provenance. A future experiment requires its own scope, run and authorization. Real pause/resume was not exercised during this uninterrupted run.

Prepared, not launched. Exact run: `runs/student636_teacher_20261015`. Draft: `plans/20261015_student636_teacher/CONTRACT_DRAFT.json`. New teacher sampling requires explicit user authorization under root AGENTS.md; the preceding native-qualification authorization had zero queries and does not cover it.

Windows entrypoints at project root:

| File | Effect |
|---|---|
| 检查学生636教师续行准备.bat | Validate draft sources, accepted qualification and read-only resources; no model load |
| 查看学生636教师续行状态.bat | Read-only status |
| 监控学生636教师续行.bat | Existing read-only TUI; Q closes only the monitor |
| 发车学生636教师续行.bat | Refuses the draft; after authorization, checks a frozen contract before dispatching a hidden worker |
| 暂停学生636教师续行.bat | Requests STOP for this exact unfinished task |
| 恢复学生636教师续行.bat | Uses the contract recorded in this exact run manifest; preserves charged work |

Do not edit draft authorization fields as a substitute for a user instruction. After authorization, record that exact instruction in a separate CONTRACT_FROZEN.json, retain the draft and recompute its digest. Native entry and teacher run only on CUDA:0 with verified NVIDIA rendering, serialized through existing project resource ownership. No CPU fallback, training or downstream launch.

Pause is acknowledged at reconstruction H6 or teacher-query/control boundaries. A query output is committed before acknowledging STOP; a paused unfinished case is reconstructed from reset on resume (up to one extra attempt per case). Repeated pauses can exhaust that allowance. Do not remove project STOP, locks, attempted-query markers or failed outcomes. An uncommitted query attempt requires diagnosis; it is never permission to sample again.

Per-query cache receipts and arrays live in `units/teacher_queries`; native entry rechecks in `units/entry_revalidation`; completed scientific cases in `units/continuations`. `budget_ledger.json` counts attempted controls/resets/queries across pauses. `PIPELINE_STATE.json` distinguishes PAUSED, BUDGET_EXHAUSTED, FAILED and COMPLETE. Only a valid complete two-case RESULT.json supports the registered scientific reading.

Static validation is CPU/read-only. It hashes the original external teacher file (about1.07GB) and explicitly designated read-only environment resources. It does not test real teacher inference, real pause/resume, memory coexistence or native end-to-end execution. Those limits must remain visible until an authorized real run provides evidence.
