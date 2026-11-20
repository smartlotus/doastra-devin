# Actual teacher lineage and the next scientific decision

The new saved-array audit is TEACHER_RAW_STATS_DENSE_LINEAGE_20261015.json,
reproduced by audit_teacher_raw_lineage.py. It executed no model, training,
simulation, reset, feature extraction or teacher query.

## What is now directly verified

- BRIDGE_CONFIG and FTE_SPLIT bind the same original teacher receipt SHA-256.
- All 28 selected episode IDs, seeds, true action counts and success/validity
  fields match that receipt and their material episode metadata.
- All stored action-array checksums match each episode's cache.json.
- Recomputing min/max from the true executed prefix of the 24 training
  episodes exactly reproduces ACTION_STATS. Copied terminal padding is excluded.
- All 27 F4 dense-cache files match their recorded hashes. Every cached label
  and target index exactly matches the corresponding raw executed actions under
  that same normalization:23 training groups and4 validation groups. The 10-step
  training episode46015 contributes to stats but has no legal dense group.
- Raw collection split tags predate the later FTE24/4 split. Both are retained;
  a generic raw 'train' tag is not evidence that all28 entered FTE training.

## Corrected interpretation

The operative dense-cache source is the separate teacher-executed collection
runs/rbc_teacher_rollouts_20261006, with40 recorded attempts at46000-46039 and
28 qualified demonstrations. It is not the G05 simulation_expert243-episode
bundle. BRIDGE_CONFIG explicitly excludes the40 script-expert episodes.

The earlier lack of catalog-cache hash matches does not establish a missing
conversion between G05 and F4. They are separate recorded branches. Do not
require a fictitious G05-to-F4 link before evaluating the frozen students.
The G05 identities remain conservative historical exclusions.

This closes raw-action-to-normalization-and-dense-label lineage for the actual
FTE/F4 branch. The existing control-reuse audit binds these inputs to the reused
controls. It does not certify the complete teacher pretraining history, every
other late/angular/coupled input's historical physical state, all rejected
expert attempts, or global non-overlap of any future physical states.

## Research question now worth resolving

The positive400-update Student636 cycle is complete. Both candidates recover
both directly trained, correlated B states; both controls fail. Each endpoint
retains the one inspected old-skill state. No claim of independent transfer or
algorithmic novelty follows.

Stop expanding generic history scans. Design a bounded prospective frozen-pool
behavior test (the existing Level B claim) with a concrete scientific endpoint,
model-blind allocation, sample/precision basis, separate retention assessment
and explicit stopping. Preserve the unresolved stronger Level A claim as
UNKNOWN. New evaluation remains unlaunched; the current request is design/code
preparation and web scientific review, not an inferred expansion of run caps.

The web review should also consider whether direct full-reset performance is
too insensitive to a local correction, and whether a separately specified,
control-defined recovery distribution is a better first transfer test. Any
such distribution must be declared before candidate outcomes and must not be
misreported as unconditional full-task performance. Choose one minimum next
step, with a falsifiable outcome and no automatic extra updates or seeds.
