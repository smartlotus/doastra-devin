# Next diagnostic: post-contact execution versus action-loop error

N20 repair closed the exact masked-terminal target version. Candidate 6101 reached separate position and yaw minima but remained in prolonged contact; candidate 6102 and both controls completed. This pattern makes another seed or update sweep uninformative.

The next bounded action is an offline audit of the four saved raw traces. It will align contact onset, position and yaw minima, lane provenance, executed chunks, and the unconstrained sixth terminal lane. It will compare the candidate/control trajectories at the same steps and classify the failure as either a post-contact execution/termination mismatch or a seed-specific action-loop divergence. It uses no new teacher query, reset, model update, or GPU run.

Only if this audit identifies a new, testable intervention will a new contract be prepared. The exact N20 repair remains closed, and no extra N20 training, seed, threshold, or evaluation retry is permitted.
