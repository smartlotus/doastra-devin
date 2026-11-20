# N23 matched terminal supervision controls

Exact run: `runs/matched_terminal_20261012`. Only two candidates are trained (200 updates each). The two full-window controls are the unchanged N18 checkpoints used directly; their original receipts and bytes must remain untouched. Four known-state H6 episodes, no new teacher queries or reset states.

The Prepare, Launch, Pause, Resume, Monitor and Status BATs are named `N23匹配终止监督`. Use the monitor at any time; Q only closes it. Stage checkpoints and worker ownership are independent of the monitor and Agent session. Pause checks at optimizer/replan boundaries; a training pause commits model, AdamW, both samplers and Python/NumPy/Torch/CUDA RNG. An uncommitted simulation episode can be recomputed; committed episodes are SHA-verified and skipped. Resume binds only this run, preserves cumulative budgets and refuses cap-exhausted stages. Manual STOP is never consumed by automatic observation.

Caps: qualification 60 seconds, two candidate trainings 120 seconds each, evaluation 600 seconds. Total registered stage-active cap is 900 seconds. Resource waiting is visible in the existing snapshots. This is a local known-state learning comparison; no confirmation or novelty claim follows from engineering acceptance.
