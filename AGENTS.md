# DoAstra project instructions for Devin

## Paper sprint (in force since 2026-11-20)

The user redirected the project to a 12-week sprint toward one SCI journal paper. A local architect session designated by the user owns the plan and reviews every delivery. The sprint files take precedence over the rest of this file, the legacy handoff and protocol, and the project skills.

- Before any work, read [the sprint overview](sprint/README.md), [the plan](sprint/PLAN.md), [the execution protocol](sprint/PROTOCOL.md) and your lane brief under `sprint/lanes/<lane>/`. For a sprint lane these are the required reading. The legacy documents and skills are optional references.
- Work only inside your lane's directory on its `sprint/<lane>` branch. Deliver each work package through its own pull request and end your turn. The coordinator session accepts, merges and dispatches by the fixed rules in [the coordinator handbook](sprint/COORDINATOR.md); `[ARCHITECT]` and user comments override it.
- Compute every metric with `sprint/lib/goalmetrics.py`. Record evidence to the minimal standard in the plan. Leases, guards, wake-up schedules and byte-readback receipts are not part of sprint work.
- The A, B, ACT, SmolVLA, π0, CubePlace and Can lines, their audits and the cloud migration are closed. Leave them as they are.
- Real-robot motion, manuscript submission, public release and new automations each need the user's explicit instruction.

## Legacy reference

The remainder describes the project before the sprint. Use it for Colab, Drive and environment mechanics, or when the user explicitly asks for legacy work.

For legacy work, read [the current handoff](.ops/PROJECT.md), [the local coordination protocol](.ops/PROTOCOL.md), and the complete [DoAstra research skill](.agents/skills/doastra-research/SKILL.md) before carrying out substantive work. Read its relevant references. For research questions, hypotheses, experiments, results, or manuscript claims, also read the complete [Scientific Discovery skill](.agents/skills/doastra-scientific-discovery/SKILL.md) and its routed references. [The setup guide](devin/SETUP.md) locates every skill. If the host has no skill auto-discovery, read the files directly.

- Use the latest handoff and exact run evidence for authority. Older starter documents, archived Windows paths, and old readbacks are historical locators. Keep one writer per run. Align ownership with the current handoff before taking a control action. Preserve user STOP, sealed validation, immutable historical contracts and budgets.
- Work in this private repository on scoped topic branches under the coordination rules. Check active work before editing. Checkpoint reviewed code, contracts, and small evidence only. Treat declarations in old Windows automation and local grants as historical context subject to the currently authorized scope and account.
- Colab is the usual compute location. Read the [Colab skill](.agents/skills/doastra-colab/SKILL.md) and [cloud persistence skill](.agents/skills/cloud-direct-write/SKILL.md) before provider work. Use exact provider identities, bounded work, complete checkpoints, Drive byte readback, and release receipts. Authenticate through approved provider mechanisms. Keep original datasets, checkpoints, wheelhouses, and runtime caches in cloud storage.
- Preserve separation of development checks, accepted experiment evidence, closed-loop ability and scientific claims. Maintain English manuscripts and their traceability to the registered comparisons. S1 is closed. L1 continues only through the paper sprint.
- Run `python3 -B scripts/devin/check_bundle.py` on a clean checkout. Python 3.11+ and Git are sufficient for the smoke check. Historical Windows launchers are retained for provenance and the original owner. Follow the portable setup and the current exact provider contract on Linux.
- Respect the original project boundary for external read-only sources. DoAstra's historical operator instructions are preserved in [the source record](devin/original/AGENTS.windows.md), including the N9 BAT/TUI conventions. Web review remains paused.

The [source map](devin/SOURCE_MAP.md) names the authoritative source checkouts and the purpose of this branch. [The evidence inventory](devin/evidence/README.md) identifies portable evidence and Drive-backed originals.
