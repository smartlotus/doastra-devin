# N33: learning two feasible recovery paths

Registered before scientific training or outcomes. Follows the named N32 proposal, not a change to N32. User authorizes bounded L1 simulation and the additional Peru adapter. S1 and CubePlace remain outside this cycle.

## Question and competing explanations

Can a frozen-encoder student acquire two reference-feasible recovery behaviors through corrective demonstration mixing while retaining its previous coupled completion skill?

1. Missing useful recovery supervision: N31 fresh-reset transfer failed; N32 students stalled where the reference recovered. Adding the successful paths should improve local continuations beyond matched continued training. Negative local results weaken this exact mixture/update explanation, not the whole corrective imitation family.
2. Limited fitting or representation: feasible actions may remain difficult for the fixed conditioner/head. Offline legal-lane fit remains poor and continuations fail. Good offline fit with failed rollout instead favors coverage or compounding error; neither uniquely proves representation adequacy.
3. Interference or narrow imitation: one path improves but the other or retained skill regresses. Correlated teacher visitation may be too narrow for learner deviations. Successful local learning without fresh-reset evidence cannot establish transfer.

N32 supplies 53 contexts/313 executed lanes: only two student-induced cut inputs, 51 teacher-visitation inputs, trajectory sizes 45 and 8, terminal masks 4 and 3. Neither DAgger iteration nor 53 independent learner states. Teacher feasibility does not prove student capacity.

## Fixed intervention and controls

Four matched float32 AdamW trainings, seeds 6101/6102, each 200 updates from the named N30 candidate endpoints at actual optimizer step 3600 to 3800. Preserve head, optimizer, Python/NumPy/Torch/CUDA RNG and four source samplers. Persist a fifth generator at seed+400000. Draw all five streams identically in each pair, including the original unused tail draws.

Each update has 384 contexts. Control: 192 dense, 96 old late, 48 angular, 48 old coupled. Candidate replaces the final 24 old coupled slots with 24 recovery contexts, exactly 12 from each episode. Equal angular weight, update count, original streams, endpoint rule and architecture. Per-context SmoothL1 uses executed coordinates only; no padding supervision. No new teacher action query, no collection, no additional reset pool.

Evaluate all four endpoints on two genuine N32 cut600 states (400 remaining actions) and one prior coupled cut870 (130 actions): 12 complete continuations. Replay immutable source prefixes; compare physical cuts and genuine banked first policy inputs. H6 and success dxy<=15mm AND absolute yaw<=5deg remain unchanged. Source-prefix actions are historical, continuation actions come only from the assigned head.

## Decision and completion

Primary local signal requires BOTH candidate seeds successful on BOTH recovery states, at least one matched control failure at each recovery state, and no retained-state control-only success. Otherwise a complete healthy matrix closes this exact 200-update mixture recipe. No extra epochs/seeds/mix sweep/horizon extension. Keep all outcomes, including losses.

Report per-state/per-seed paired deltas and discordances, final distance/yaw, full continuation progress, action magnitude/contact proxies, first predictions and legal-lane offline fit on both recovery paths and retained support. Two selected states and two optimization descendants are too few and dependent for a population confidence interval or new-reset generalization claim. Do not bootstrap 53 contexts as independent trials. Uncertainty is explicit finite-scope evidence, with alternative explanations preserved.

Cycle completes when frozen identities, valid 12-cell raw matrix, paired comparison, behavioral analysis, alternative-explanation update, reproducible audit and handoff exist. A technical failure or budget exhaustion is an incomplete matrix, not a negative scientific result. Self-audit is not independent model review. No independent confirmation data is opened in this cycle unless a separate subsequent contract is justified.

## Cost, staged admission, review

Engineering: relevant CPU tests, 53-context encode, real STOP4/resume8 versus uninterrupted8, four 8-update endpoints and 12 short bank admissions (12 actions each). Hard ceilings: encoding120s, each training120s, short evaluation600s; at most40 executed engineering optimizer updates, no teacher sampling. Preserve failures and budget ledgers.

Science: 800 updates, 12 continuations, 53 encoded contexts; cumulative hard ceilings encoding120s, each training120s, evaluation600s, total1200s excluding resource wait/dispatch/audit. These are NEW prelaunch hard ceilings chosen from the prior proposal's nominal advisory estimates, not retroactive amendments. Previous N30 eight-cell evaluation spent124.6s; expected N33 about3-6min, sufficient margin within600s. Exhaustion cannot be cleared or implicitly extended.

Review before freeze: reference inputs/raw [1:7] slice/terminal masks qualified; matching old stream restoration and five-stream resume must pass; cross both seeds with both states; maintain local scope and known-state leakage disclosure. The mixture jointly adds recovery support and reduces old-coupled weight: it estimates this replacement intervention, not data addition alone. There is no equal-query alternative collection or architecture ablation, so no efficiency or algorithm novelty claim. Peru calls only the fixed project operator; existing detached supervisor retains sole experimental write ownership.

If strict signal passes, next proposal is a separately frozen 20-new-reset development comparison with disjointness, fixed inference and paired uncertainty; that is still not independent confirmation. If it fails, smallest next budget should distinguish fit failure from off-path coverage using the recorded feature residuals and trajectories before any new training. Stop this recipe, retain negative evidence, revise the next plan from observed behavior.
