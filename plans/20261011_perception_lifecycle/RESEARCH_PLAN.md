# N9: perception lifecycle diagnostic before interpreting optimizer-seed failure

N8 completed 120 episodes and passed the bookkeeping/raw-action audit, but its registered calibration reading is `baseline_not_calibrated`: seeded 6101 scored 7/10, 4/10 and 6/10; seeded 6102 scored zero in all three pools. All old reference cells were also zero.

New raw evidence changes the next spend. The first served chunk is different across all 30 initial states for the first model, seeded6101. For each later model it is exactly identical across all 30 states. On the same ten F3 physical states, old6101's N8 first chunks differ from its historical F3 chunks by 0.09–0.12 maximum absolute action units, while initial joints, block, target and end-effector coordinates agree exactly. This is consistent with a perception/lifecycle defect and is not enough to conclude that initialization caused the seed-floor pattern.

The installed MuJoCo `Renderer.close()` frees its GL context before its MjrContext, and the serving encoder owns an auxiliary RealBackend whose renderer is closed between model evaluations. A wrong-current-context GL resource teardown is a concrete mechanism to test, not an established cause.

## Minimal controlled experiment

Two isolated processes, each owns its own primary and auxiliary backend. Three reused F3 states, selected as the first three sorted seeds without using outcomes. Capture both RGB images and exact physical fingerprints in three phases: initial primary, auxiliary alive, auxiliary closed. Arm A uses native `auxiliary.close()`. Arm B binds the auxiliary's own GL context, releases its owned MjrContext before destroying that GL window, then calls the native backend close with the MjrContext pointer cleared. No installed files, models, physics, task tolerances or prior run records are edited.

18 reset observations, zero step actions, zero training, zero teacher sampling. Per-camera healthy means uint8 RGB standard deviation >=1 and zero fraction <=0.99. Native after-close unhealthy at >=2/3 states with fixed-arm all healthy, healthy initial/live phases in both arms, and full physical parity produces `lifecycle_corruption_reproduced`. All healthy produces `not_reproduced`; other patterns are `unresolved`. These diagnostic thresholds and branches are frozen before running.

Each arm has a 15-minute cumulative cap, total30 minutes; expected about1–3 minutes including isolated runtime/context startup. A pause is checked at each reset boundary. An incomplete arm preserves an attempt directory and replays at most9 reset captures in a fresh process; completed arms and their receipts are retained. No arbitrary GL state snapshot is claimed. GPU/render execution is serial; resource admission does not kill other tasks.

If corruption is reproduced, prepare an operationally corrected NEW calibration evaluation identity using the same retained weights and states, with camera validation, and reassess seed effects only after it. Do not rewrite the old N8 result or market an engineering repair as a learned method. If not reproduced, investigate input/conditioning records without assuming pool complexity or raising the training budget. No branch is an automatic budget extension or an old-contract threshold change.

The current user's automatic PushT mainline continuation goal authorizes this bounded follow-up. CubePlace/P2 remains outside this chat. Code tests pass five CPU cases covering correct release order, no double release, black-frame health, physical drift and incomplete matrices; actual GL behavior is what the formal probe now measures.
