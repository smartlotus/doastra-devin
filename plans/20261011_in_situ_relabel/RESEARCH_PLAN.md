# N13: in-situ teacher-state relabeling on student failure resets

N12 showed that the unchanged DDPM-100 teacher solves five of six selected reset states, but it did not test the student's late off-policy states. N13 collects teacher labels at the actual states visited by one frozen, camera-qualified N11 student on those same six reset seeds.

The six seeds and previous failure groups are fixed from N12 before collection. The student is not retrained in this diagnostic. At most six teacher queries are admitted per episode and 36 attempted queries in total, with balanced phase ceilings for approach, rotation completion and endgame. Each attempt is charged before teacher inference; committed episodes are skipped on resume.

The teacher serves the registered raw `[1:7]` slice. Every queried two-frame window passes the existing camera-health gate. Raw teacher actions, student executed chunks, selected RGB windows, hashes, phase labels, and action provenance are retained. Full RGB history for every step is not claimed.

Reading: this is a coverage and label-alignment diagnostic. A complete qualified run reports phase-wise teacher/student action disagreement and whether labels were obtained on student failures. It does not claim that relabeling improves learning. A follow-up training contract is only warranted if the receipts show valid labels in the targeted failure phases; no threshold, seed, or budget is changed in this run.
