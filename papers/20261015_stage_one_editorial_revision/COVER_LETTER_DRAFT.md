# Cover letter draft — human factual declarations deferred

Dear Editors,

Please consider the manuscript **“Task-Trained Visual Encoders for Compact Visuomotor Control: A Paired Capability–Cost Study”** for consideration as an empirical robotics article.

The study examines a practical choice when a task-trained diffusion teacher is already available: retaining its visual conditioning while replacing iterative action generation with a compact deterministic head. It reports a paired capability–cost comparison in a custom SO100 planar pushing simulation, including an accelerated DDIM25 teacher and a robot-oriented representation control.

A separately fixed same-graph comparison preserves architecture, observation processing, action supervision and head-training schedules while replacing the complete visual encoder weights with one untrained realization. The retained trained heads achieve 50/100 and 41/100 successes versus 4/100 and 10/100 for the controls, yielding paired advantages of 46 and 31 percentage points. The manuscript explicitly limits this interpretation to the fixed graph, endpoints and retained state pool.

The article also preserves the capability deficit relative to the generative teacher and adverse corrective-fitting/recovery evidence. It does not claim a new distillation algorithm, physical-robot validation, independent cross-task generalization or a whole-system speedup. An anonymous numerical archive supplies 1,300 primary/supplement outcomes and executable reproduction scripts; limitations of inherited provenance and full simulator reproduction are disclosed.

This letter is a preparation draft. Author identities, correspondence details, exclusive-submission statements, author consent, funding, conflicts and release permissions must be supplied and verified by the human authors before it is sent. Substantial AI assistance is described in the manuscript and requires the authors' factual confirmation.
