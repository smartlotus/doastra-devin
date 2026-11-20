# Short-term01 ACT training controls

These controls target only `runs/short01_act_formal_20261017`. The five root BAT files use the existing runtime through `operations/short01_act/entry.ps1`: `Launch_SHORT01_ACT.bat`, `Pause_SHORT01_ACT.bat`, `Resume_SHORT01_ACT.bat`, `Monitor_SHORT01_ACT.bat`, `Status_SHORT01_ACT.bat`.

Launch creates an independent hidden worker through the tested Windows WMI mechanism; closing the launcher does not send STOP. Launch and Resume are distinct. An existing owner or a nonclean resume state refuses dispatch. A stale owner needs identity investigation, not deletion.

Pause writes only the run-scoped STOP request. The active optimizer update or diagnostic finishes; the next safe boundary saves complete model, optimizer, scheduler, sampler, RNG and cursor and closes the session. Status distinguishes the request file from final PAUSED status. No microbatch is silently replayed. Unknown interrupted work prevents automatic continuation. Resume verifies the clean cursor/checkpoint, then archives only this run's STOP; a project-root STOP still blocks it.

Monitor reads persisted stage/cursor/cost every5seconds; it has no launch/resume/pause keys. Ctrl+C or closing its window affects only observation. Progress is a completed optimizer-update count per seed, not a success-rate or ETA claim. The expected update/diagnostic response time depends on measured hardware; a current diagnostic is at most one complete frozen split. Retained evaluation and V2 delivery are later stages, not part of a training-complete message.

The formal training code and shared runtime sources are frozen at launch. Do not hot-edit them. New evaluator/report code can be prepared separately without changing those bound files.
