# N11 draft: matched-initialization execution-time supervision under qualified perception

Status: implemented and verified preparation, with the fixed details recorded in CONTRACT.json before launch. The user's autonomous PushT mainline authorization covers preparing, verifying and then launching this bounded follow-up.

## Evidence and question

N9 reproduced auxiliary-renderer teardown turning both primary cameras black; bound-context release prevented it with exact physical parity. N10 re-evaluated unchanged weights and states under healthy perception: both seeded ordinary-supervision heads passed the same calibration rule (6101 F4/F3/P7:7/10,4/10,5/10;6102:4/10,5/10,5/10). Old FTE heads also recovered. The previous multi-model floor cannot be treated as clean optimizer-seed evidence. N10 was an engineering repair, not newly learned behavior.

F4 also lacked explicit head initialization seeding. Its original loss comparison therefore combines a perception/order defect with uncontrolled initialization; the historical negative label remains in place but cannot settle the execution-loss hypothesis. The next useful question is whether the same execution-time supervised objective improves behavior **when initialization, sampler, data, optimizer, endpoint and valid perception are matched**.

## Proposed fixed design

- Reuse ordinary supervised controls `runs/baseline_stability_20261011/training/seeded_6101` and `seeded_6102` at their exact3000-update endpoints. N10 qualified their behavior; hashes and as-run training code must be pinned. Do not retrain or select a better control.
- Train two candidate heads, seeds6101/6102, on the identical F4 dense cache (23 usable train episodes, four validation episodes). Seed Python/NumPy/Torch/CUDA before head construction, exactly as the retained N8 control implementation. Record a digest of reconstructed initial weights and compare same-seed fresh constructions in engineering fixtures. The original control did not archive its initial weights, so the matching evidence is its pinned seeded construction code and deterministic reconstruction; state this limit.
- Same hidden256 six-action head, batch64 six-context groups, sampler seed=optimizer seed,3000 updates, lr0.0003, float32, AdamW weight_decay0.01, SmoothL1 beta0.02, fixed endpoint. Only the objective differs: control ordinary mean supervised loss; candidate `(L_sup+L_exec)/2`. The common-time aggregation selects lanes5…0 from contexts t−5…t, with the same exp(-0.01*age) weights and real teacher action at t. Coefficient1 is frozen; no sweep. The loss scale and gradient allocation differ by design, so do not claim effective gradient magnitude is fully controlled.
- Evaluate four endpoints (two retained controls and two new candidates) in H6 on the same complete20-state F4 pool.80 episodes,1000 steps maximum, no new states, no teacher action query, no TE deployment arm. Use the N10 validated owned-context cleanup and check every two-frame/two-camera window before inference. Persist camera receipts, generated chunks, actual actions and phase trajectories.
- Fixed caps: each candidate training30min, evaluation60min, total120 active minutes. Expected approximately12–20min from previous measured rates, plus preparation/resource wait.

## Proposed registered decision

First require technical validity and healthy cameras on every unit, exact paired physical states and fixed checkpoint identity. If either retained control falls below4/20 in this exact round, report baseline instability and do not claim a method effect. Otherwise compare candidate-minus-control per optimizer seed with exact McNemar and paired bootstrap95% intervals.

Only if both paired bootstrap lower bounds exceed zero is there a development recipe signal warranting a new independent-confirmation design. Any other complete pattern closes this exact matched-loss version without adding seeds, tuninglambda or inflating sample size. Improvement at only one seed is unresolved, not a pooled method success. Failure-phase changes are descriptive, not invented causal proof. Retained states are reused development data, and execution-consistent supervision is not a novelty claim.

## Required implementation before launch

Full update checkpoints (model, optimizer, all RNG, sampler and cumulative budget), safe scoped pause/resume on the exact new run, immutable source/input closure, fixed-endpoint serving, detached process lifetime, only one heavy GPU/render worker, exact episode deduplication, camera guard and action provenance, read-only TUI and CRLF BAT entries. Reuse valid existing lifecycle evidence and test only the affected matched initialization/loss/serving/reading paths. No frozen N8/N9/N10 source or result may be overwritten.

Engineering verification:12 CPU cases pass across the affected suites. Candidate fresh construction is bit-identical to the retained seeded construction; lambda0 uses the same initial parameters and sampler and reproduces the retained training function's endpoint exactly on the fixture, whilelambda1 is the actual objective difference. A pause after update4 followed by resume to update8 matches uninterrupted candidate training bit-for-bit and retains the cumulative budget. The full80-cell qualified evaluation fixture commits camera/provenance records and resumes without loading models or repeating committed cells. Gates refuse unhealthy/incomplete matrices and require both seeds. These fixtures are not scientific GPU training or policy competence evidence.

If this valid-perception matched objective is negative, move to evidence from the actual rotation/endgame trajectories or representation/data coverage. Do not replay the old impaired-perception budget escalation. No CubePlace/P2, RL, physical robot or publication action is included.
