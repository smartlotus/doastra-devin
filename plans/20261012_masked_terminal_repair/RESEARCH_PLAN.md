# N20 repair: legal terminal-target supervision

The original N20 run is retained as an immutable execution record. Its raw audit found that its worker did not implement the frozen intervention: it repeated one terminal feature and used a squared-error expression instead of the specified 50/50 context mixture and per-context masked SmoothL1 loss.

This repair uses the same twelve complete windows, the same genuine five-lane terminal window, the same two seeds, 200 updates per arm, and the same four paired known-state evaluations. It changes only the implementation needed to match the already registered intervention: each candidate batch contains 192 dense contexts and 192 sampled late contexts; every context is normalized by its legal coordinates before the batch mean. Full contexts have six legal lanes; the terminal context has five. Controls are the retained N18 full-window endpoints and are not retrained.

The run has zero new teacher action queries and zero new reset states. It is a new identity because the old execution cannot be rewritten. A masked candidate-only recovery with no full-control-only recovery is the only positive local reading. All other complete matrices close this exact repair without extra seeds, updates, states, or threshold changes. This is a known-state learning check, not generalization, confirmation, or a novelty claim.
