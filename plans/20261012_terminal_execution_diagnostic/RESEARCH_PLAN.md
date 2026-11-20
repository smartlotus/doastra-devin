# N21: fixed-endpoint execution-length diagnostic

The corrected N20 run showed a seed-specific post-contact loop: candidate 6101 begins contact at step 675 and remains in contact through step 803, while its closest position and lowest yaw occur at different times. N19 established that the teacher's terminal chunk physically executes only five lanes. N20 still evaluates six lanes per chunk.

N21 keeps all four N20 endpoints fixed and evaluates the same 600-step known-state prefix with `executed_length=5` from every six-lane prediction. It uses the same late state and camera hashes, four paired episodes, zero updates, zero teacher action queries, and zero new resets. The five-lane arm tests whether executing the unexecuted sixth lane is the immediate source of the post-contact loop.

Registered reading: `terminal_lane_execution_resolves` requires candidate 6101 to succeed with five-lane execution, control 6101 to remain successful, and candidate 6102 to avoid regression. Every other complete pattern closes this diagnostic without training, seed, threshold, or evaluation expansion. A positive result is a deployment execution finding; it is not a learned-method or novelty claim.
