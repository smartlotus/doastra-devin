# N24 operator guide

Exact run: `runs/terminal_development_20261012`. First twenty valid states from fixed interval 20292001–20292100 are selected without model forwards, then four unchanged endpoints run eighty original-H6 episodes from full resets. No saved action prefix, tail substitution, training, or teacher action query.

The Prepare, Launch, Pause, Resume, Monitor and Status BATs are named `N24未见初态评测`. Q only closes the monitor. The detached worker remains independent of Agent/TUI sessions. A pause saves the completed pool/reset or episode units; an uncommitted episode can be recomputed. Resume verifies exact input/source/endpoint hashes and cumulative caps (120 seconds pool, 1200 seconds evaluation). A budget-exhausted run remains retained and cannot be implicitly extended. Manual STOP remains authoritative.

The TUI shows current stage, committed reset/episode counts, heartbeat, resource status and failure. Native acceptance uses only previously used 20287007, not any of the new interval. This is development transfer, not confirmation or publication.
