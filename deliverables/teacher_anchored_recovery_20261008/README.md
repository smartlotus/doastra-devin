# Teacher-anchored PushT recovery: local simulation delivery

This package presents the executed 2026-10-07 plan's bridge and conditional
recovery comparisons. It requires the existing local project, its pinned
read-only Python/simulator runtime and verified teacher weights. External
checkpoint bytes are **not bundled**. No real-robot or independently confirmed
generalization claim is made.

## Evidence and actual capabilities

- Original FTE-6 seed6101/6102: 11/20 each on the same home developmental resets.
- D: same-round original 12/20, equal-budget teacher-only continuation 10/20,
  student-state correction 10/20. Stop additional training of this recipe.
- E2: four preselected training states; original FTE 1/4, retained DDIM-25
  teacher 1/4, bounded short teacher assistance 2/4. Only one additional case
  is completed; this is a small route signal, not quality confirmation.
- Historical G04 DDIM-25: home84%, shifted macro56%, versus teacher84%/62%;
  about3.89x acceleration, but the registered5pp gate remains MISS.

The default retained artifact is the original FTE bridge. It uses the frozen
task-trained teacher encoder plus a six-action head. The unused denoising
U-Net is released in FTE-only residence; teacher/hybrid residence retains it.
Standalone FTE measured chunk p95 is10.103ms, cold maximum707.729ms. These are
not complete-loop or worst-case real-time guarantees.

## Run and observe in the existing workspace

From `C:/Users/28389/Desktop/doastraforgpt`, use the supplied BATs:

- `Monitor_FTE.bat`: read-only live/saved progress; Q only closes monitoring.
- `Launch_PlanE2.bat`, `Pause_PlanE2.bat`, `Resume_PlanE2.bat`: the bounded E2
  simulation comparison. All twelve committed episodes already exist and
  should be read from receipts rather than spent again.
- `Launch_PlanD.bat`, `Pause_PlanD.bat`, `Resume_PlanD.bat`: the completed D
  comparison, with its preserved caps and source inputs.

Frozen runs require their recorded runtime source identity. If source files
have evolved, use the recorded commit or a verified authorized runtime repair;
do not delete hashes, locks, STOP or ledgers to make a launch pass.

The reference FTE checkpoint is resolved from
`runs/fte_bridge_20261007/HEAD_POINTER_FULL.json`; its original configuration
and action statistics are in the same run. The live serving implementation is
`research/skill_recovery/teacher_feature_bridge.py::FTE6Server`, using the
explicit run directory to read its exact normalization.

`ddim25_local_preview/load_ddim25.py` contains the existing local teacher
loader, verified checkpoint dependency and frozen scheduler override.
Read its adjacent README/configuration before use. The quality-speed table
is historical G04 evidence and must not replace the new E2 four-state scores.

## Media and interpretation

`media/` contains sampled MP4 success/failure clips from E2 teacher and hybrid
arms. The first success and first failure by seed are selected for each arm;
this is an illustrative subset, never a success-rate sample. Frames use a
10-step stride, a60-frame cap and10fps playback. Long episodes' videos omit
later frames and are not full wall-clock recordings. All attempts' numerical
trajectories remain in `runs/fte_followup_e2_20261008/units/e2/*.npz`.

`CURRENT_RESULTS.json`, `MEDIA_MANIFEST.json` and `MANIFEST.json` separate
actual results, selection/format limits and local package checksums. Scientific
reports are indexed in `reports/fte_plan_completion_20261008/COMPLETION_AUDIT.md`.
