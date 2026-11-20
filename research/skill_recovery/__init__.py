"""Skill recovery: the 2026-10-06 student-failure diagnostics and R-BC recipe.

This package implements the recovery cycle defined in
``plans/20261006_science_first/`` (webhelp copy: ``webhelp/DOASTRA_SCIENCE_RECOVERY_20261006/``):

* :mod:`research.skill_recovery.probe` - the mechanism diagnostics that decide
  the next training investment, writing ``MECHANISM_PROBE.json``;
* :mod:`research.skill_recovery.spatial_student` - the R-BC spatial student
  (``RBC-SPATIAL-20261006``) with its own normalization;
* :mod:`research.skill_recovery.train` - the single BC-only recovery recipe;
* :mod:`research.skill_recovery.rollout` - the paired development closed loop
  (R-BC vs the old BC checkpoint on the same dev resets, H6/H1/H1+TE);
* :mod:`research.skill_recovery.teacher_rollouts` - data increment option A
  (teacher-executed trajectories from training-condition resets);
* :mod:`research.skill_recovery.relabel` - data increment option B (teacher
  corrections on student-visited states).

Boundaries: no final-evaluation reset enters training or selection; frozen G05
runs and their reports are read-only; every GPU entry point refuses to run
without a user authorization bound to this package's config digest.
"""
