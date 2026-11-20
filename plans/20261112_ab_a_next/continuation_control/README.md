# A-line continuation controls

These controls use the existing A-line `reports/ab_a_next/STOP` marker. The CPU audit and both native qualification admission paths already check this marker. The marker applies to the AB11.12 A-line worktree.

Open `View_A_Line_Status.bat` to inspect the current status. `Pause_A_Line.bat` records a user pause. After an explicit user instruction to resume, `Resume_A_Line.bat` clears the marker owned by this control. A marker created by another control requires its owner's handling.

The command-line equivalents, from this worktree, are:

```powershell
python -B research/ab_a_next/continuation_control.py status
python -B research/ab_a_next/continuation_control.py pause
python -B research/ab_a_next/continuation_control.py resume
```

After resuming, read `.ops/PROJECT.md`, reconcile the saved original cloud receipts, and reclaim task `ab-a-next-20261112` through the existing Ops protocol. Use the current branch `codex/ab-a-next-20261112`. The next research action is recorded in the stage closeout report. Resume opens admission. Experiment selection and execution follow their existing frozen contracts and entrypoints.

The controls operate on local admission. Their status describes whether new A-line work may be admitted. Cloud workers have their own lifecycle and require their original control mechanism if active. The 14 November closeout independently verified the relevant cloud versions terminal before recording the pause.
