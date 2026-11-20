# N28 controls and evidence

Exact target: `runs/initial_block_20261012`, contract `355470aa127e6b795d97ced134ce22a64aeb4d8e52163c5bde71f6431b900856`. Current run is **COMPLETE4/4**, registered `one_initial_block_insufficient`; never resume it for more blocks or a better score.

`查看N28首块诊断.bat` and `监控N28首块诊断.bat` inspect the actual completed run; the monitor is read-only and Q closes only observation. Separate Prepare/Launch/Pause/Resume BATs exist, bind the exact run and refuse duplicate/completed launch/resume. Manual Resume is explicit; automatic recovery preserves a user's STOP. Global project STOP remains separate.

The source N27 endpoints remain unchanged. A pause requests a safe boundary; an unfinished simulation is replayed from its source prefix and frozen bank. Already committed episodes are skipped after checksum/provenance checks. This is not an arbitrary-instruction simulation checkpoint. Elapsed estimates are advisory and accumulated; fixed four episodes/400 continuation actions/one first-block substitution remain authoritative.

CPU acceptance:7 tests passed. Native:two angular banks, real STOP after executing the teacher block, complete episode re-entry with subsequent student output, unchanged source endpoints and committed receipt bytes; zero new sampling/training. Native evidence is engineering only. Complete scientific audit: `reports/initial_block_20261012/N28_RAW_AUDIT.json`; English interpretation: `N28_RESULT_REPORT.md` and `N28_BEHAVIOR_READING.md`. It describes an oracle diagnostic, not student learning or a deployable free teacher policy.

The next N29 proposal is `plans/20261012_coupled_goal_reachability/RESEARCH_PLAN.md`; it is not yet runnable or launched. All historical raw evidence and exhausted time receipts remain preserved.
