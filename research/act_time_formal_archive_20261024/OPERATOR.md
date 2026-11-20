# ACT-TIME formal36 controls

All BAT files route through `scripts/run.ps1 act-time-formal36` and target only `reports/act_time_formal_archive_20261024/run001`.

- `Launch_ACT_TIME36.bat`: requires final HOST_BINDING_001.json and ADMISSION_001.json. A draft cannot launch; an existing run cannot be launched again.
- `Status_ACT_TIME36.bat`: reads local receipts and verifies local PID/creation identity. Unknown cloud state or episode counts remain unknown.
- `Monitor_ACT_TIME36.bat`: repeats the same read-only display. Q closes only the display; arrow keys cannot pause or launch.
- `Pause_ACT_TIME36.bat`: requests scoped STOP. It does not claim the worker has paused, kill processes, or change another run.
- `Resume_ACT_TIME36.bat`: deliberately refuses automatic replay. This adapter does not yet support a verified resumed formal36 run. Inspect original provider commits and UNKNOWN units before preparing a separate continuation; never delete STOP.

The frozen 36 episodes use six independent root clusters, not 36 independent samples. Cold restoration and native qualification must pass before scientific execution. The local Windows controller is required for access renewal and release; closing the monitor does not end it.
