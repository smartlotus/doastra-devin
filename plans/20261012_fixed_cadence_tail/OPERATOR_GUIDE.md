# N22 fixed-cadence tail controls

Exact run: `runs/fixed_cadence_tail_20261012`. Eight paired episodes, four fixed endpoints, same saved 600-step prefix, no training or teacher action queries, 900 active seconds including loading and replay. Native preflight is separate from the scientific run.

Use the Prepare, Launch, Pause, Resume, Monitor and Status BATs named `N22固定节奏尾动作`. The monitor reads existing snapshots; Q only closes it. Closing the monitor does not stop the detached worker. Pause requests are checked at a replan boundary, normally no more than six simulation steps; model loading can delay that boundary. A completed episode is retained, and an interrupted uncommitted episode may be recomputed on resume. Resume targets this exact run and never resets its budget. A cap-exhausted run is retained and cannot buy more time by resuming.

The original and transformed prediction chunks are stored separately. The repeat-fifth command is a diagnostic intervention, not an executed teacher target or a new training label. N20 control-training deviations remain recorded; these four endpoints are deployment assets, not a matched learning comparison.
