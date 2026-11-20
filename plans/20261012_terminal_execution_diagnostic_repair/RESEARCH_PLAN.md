# N21 repair: fixed-endpoint five-lane execution diagnostic

The first N21 dispatch is retained as `runs/terminal_execution_diagnostic_20261012`. It produced no episode because it queried the endpoint during the 600-step prefix and then rejected a real `ee_xy` prefix divergence. This is a technical prefix-replay failure, not a scientific outcome.

The repair restores the verified absolute-index prefix replay pattern and is admitted as `contract_runtime_revisions/001.json` on the original run. It replays the saved 600-step action prefix exactly, checks the paired physical state and camera hashes at the boundary, and serves the fixed endpoint only after that boundary. The continuation executes five actions from each six-lane chunk. The four endpoints, one known state, zero training, zero teacher queries, and zero new resets remain unchanged. No replacement run was created and the initial 109.26 seconds remain charged to the original 1200-second cap.

The registered reading is unchanged: candidate 6101 must succeed with five-lane execution, control 6101 must remain successful, and candidate 6102 must not regress. Other complete patterns close the diagnostic without expansion.
