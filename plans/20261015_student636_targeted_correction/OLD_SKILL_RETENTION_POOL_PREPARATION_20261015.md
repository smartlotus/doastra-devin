# Old-skill retention pool preparation — 2026-10-15

## Current history

A read-only scan of 13 result files across the 20261012 coupled/angular/initial/recovery runs found historical results on a small set of opened identities, including `20292005`, `20292018`, `20287007`, `20300005` and `20300014`. Several files are duplicated root/evaluation views. The historical evaluation directories do not provide independent `MANIFEST.json` files.

These states are development/history evidence. They are not a qualified future retention pool and must not be selected after observing candidate outcomes.

## What a future retention pool must establish

- A source manifest for each state, including task/simulator version and reset-to-initial-state mapping.
- No use in point-label selection, training, checkpoint selection, threshold tuning or confirmation-pool selection.
- A distribution that represents the old coupled skill rather than one convenient cut state.
- The same frozen Candidate/Control checkpoints and the original success predicate.
- A predeclared damage rule: Candidate-only failure on a Control-success state is a retention loss and is reported separately from recovery gain.
- A fixed pool and analysis before any candidate result is inspected.

## Current disposition

`retention870` is useful development evidence: both targeted candidates succeeded there in the current development evaluation. It is insufficient as an independent retention claim. The historical identities listed above remain excluded until their provenance is closed; no one is promoted to a future pool by this document.

The next read-only task is to locate authoritative old-coupled source manifests and their state-generation records. If they cannot be recovered, retain `UNKNOWN` and design a separately traceable future retention pool. Creating or running that pool requires a new contract and explicit authorization.

No reset, simulation, forward pass, training, teacher query or evaluation was performed.
