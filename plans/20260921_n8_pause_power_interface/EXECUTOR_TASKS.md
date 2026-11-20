# Execution Task Card

1. Preserve STOP: current N8B1000 is PAUSED, not failed.
2. Fix pf2_paired.py's discordance_sensitivity(n, loss/n) call: the second argument is target_power. Use explicit target_power=0.8 and alpha=0.05.
3. Guard the API against positional misuse and render assumptions from metadata.
4. Test the full caller/report path. Zero-loss n=148 and gain=0.015 imply power about 0.024854; the first 0.001-grid rate reaching 80% is 0.053.
5. Preserve the old N8A report, inventory affected sensitivity outputs, and regenerate into a new version.
6. Give every PF-2 contrast an independent destination; never overwrite N8A to make room for N8B.
7. Complete offline D/S/F interpretation with explicit state-audit coverage.
8. Prepare completeness checks for all four new same-seed recipe pairs; none is complete yet.
9. Only the existing operator may resume after explicit authorization, preserving committed work and elapsed budgets.
10. Update the English paper after accepted evidence; no automatic extra experiment.

Snapshot:
- N8A complete: 9/148, 5/148.
- N8B1000: two trainings complete; 4301 evaluation PASS at 6/148.
- 4302: 130/150 saved, no gate.
- 4303/4304 and N8B4000 incomplete/not started.
- 3/8 nodes complete; 11375.4 of 32400 seconds used.

Implementation scope: the PF-2 call, narrow helper API guards, rendering, output routing and focused tests. Training/runtime code and raw runs are outside this task.

Full requirements: NEXT_TASK_PLAN.md.
