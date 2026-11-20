# C013-v3 first-hit and raw-error reconciliation audit

This revision extends C013-v2 only to close the C016 validation findings. It
reuses the same 24 stored C011 trajectories and never changes the original C013,
C012, or C011 outputs. It performs no physics, rendering, policy forward,
training, teacher query, threshold search, or run-state mutation.

In addition to v2 SHA and identity checks, v3 validates the saved `dxy` and
`yaw_error_deg` arrays against recomputed geometry, excludes the initial sample
when checking post-action first-hit success, reconciles the first-hit step with
the recorded termination step, and checks exact initial-state pairing across the
four model arms for each root. Timestamp alignment remains UNKNOWN because the
stored rollout arrays do not contain an explicit timestamp vector.
