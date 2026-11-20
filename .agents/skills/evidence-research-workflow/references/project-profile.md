# doastraforgpt mapping

First read root AGENTS.md, `.ops/PROJECT.md`, `.ops/PROTOCOL.md`, doastra-research and its routed references. This profile adds no scientific-state writer.

| Responsibility | Entrypoint |
|---|---|
| Current question, authority, route and owners | `.ops/PROJECT.md`, actual run/process |
| Research contract | `docs/RESEARCH_TRACKS.md`, `plans/RESEARCH_TRACKS.json`, current frozen contract |
| Planner/executor/web roles | `docs/RESEARCH_COLLABORATION.md`; current identities/URL from handoff |
| Sealing/resources/experiments | `scripts/run.ps1`, named operations controls, immutable run contracts |
| Pause/resume/observation | Named BATs; `tools/research_wait/observe.py`, `docs/AUTONOMOUS_EXPERIMENTS.md` |
| Web delivery and capture | `tools/web-review/workflow.py`, project doastra-web-review, retained Chrome |
| Code backup | Exact task overlay onto confirmed private branch, preserving shared HEAD/index |
| Stage storage | `operations/artifact_lifecycle/control.py`, this skill's `scripts/storage.py`, `reports/artifact_lifecycle_20261018/` |

Only this project is writable. The prohibited sibling is never read. Bound external LeRobot sources remain read-only. Independent SmolVLA work and its handoff section have a separate owner. Single executing agent and heavy GPU/render owner remain the default.

The direct 2026-10-18 user retention request authorizes this addition. `USER_STAGE_RETENTION_20261018` is a provenance label, not portable authority. Maintenance code is outside the active training seal; the next evaluator seals its new integration before launch.

From the project root with the existing Python runtime:

```text
python -B operations/artifact_lifecycle/control.py plan
python -B operations/artifact_lifecycle/control.py apply --plan reports/artifact_lifecycle_20261018/<exact-plan>.json
python -B operations/artifact_lifecycle/control.py status
python -B operations/artifact_lifecycle/control.py restore --result <exact-RESULT.json> --index 0 --destination <absent-project-relative-path>
```

Historical apply only admits named COMPLETE immutable initial copies, never general repository cleanup. A phase maintenance request queues after evaluation dispatch and waits for native qualification, never changing live training. Current P2 has no parallel archive reservation: unique compression defers without mutation until verified clean evaluation closure. The executor revisits this safe deferral at the next clean boundary; it does not replay uncertain actions. Final endpoints stay hot, checkpoints retain every byte, old failures/UNKNOWN stay pinned.

`operations/artifact_lifecycle/closure_hook.py` is called once by the existing evaluation wrapper after the real scientific subprocess exits successfully and its completion receipt verifies. It invokes the admitted one-shot maintenance CLI with a 660-second bound, independently verifies its inventory, and preserves the scientific exit code on any maintenance failure. No additional permanent observer is installed. This closes the gap between an early safe deferral and eventual post-completion maintenance.

Human controls are Plan_StageStorage.bat, Apply_StageStorage.bat (exact relative plan argument; detached worker), Status_StageStorage.bat, Monitor_StageStorage.bat (read-only, Q only closes it), and Restore_StageStorage.bat (result/index/absent destination). For an interrupted operation, the underlying CLI also supports verified journal restoration and explicit reconcile-link. Preserve the original ERROR and recovery receipt; do not silently call that old operation COMPLETE.
