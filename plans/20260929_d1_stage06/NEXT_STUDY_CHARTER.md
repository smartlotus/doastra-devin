# Stage06 next-study charter — the post-release retreat conditional

Task L1-POST-V3-D1-DESIGN, CubePlace branch · written 2026-09-29T22:20+08:00 · scoped to **one** question.
Companion: [MECHANISM_OR_ALTERNATIVE_PROTOCOL.md](MECHANISM_OR_ALTERNATIVE_PROTOCOL.md).
Evidence directory: `extensions/manipulation_lab/reports/d1_stage06_release_retreat_20260929/`.

> **Status: design only. Nothing in this file is authorization.** No training, rollout, demonstration
> collection, GPU job or process-control action is authorized here. The proposed probe has not been
> written or run; §8 states exactly what is verified today and what is not.

> **EXECUTED 2026-09-29T23:15+08:00** — the probe was implemented, CPU-verified, rehearsed and run under
> the caps below. Registered read: **branch D**. Results and limits:
> `extensions/manipulation_lab/reports/d1_stage06_retreat_probe_20260930/PROBE_VERDICT.md`.
> No threshold, anchor count, majority bar or endpoint in this charter was changed before or after the
> read. Two corrections to my own framing here, recorded rather than quietly rewritten:
> the question's "all five delivered policies issue zero upward commands after release" overstates the
> evidence — only three policies ever reached a release row, and one of them (pool 2 882011, the single
> credited success) did ascend past 45 mm; and §6's borrowed cost bound of 21.6 ms per row under-stated
> per-cell cost by roughly 60× at first call and over-stated the pass by the same factor once measured,
> which is exactly why the rehearsal step was made mandatory before batching.

**Question.** Why do all five delivered D1 policies issue zero upward commands after they release the
cube inside the goal tolerance, when every demonstration episode does? Either the mapping exists but
does not fire on the policy's own state (**H1**), or the retreat conditional was never learned (**H2**).
These route to different next objects — inference/execution design versus a demonstration-protocol and
training change — and existing traces cannot separate them.

---

## 1. Evidence motivating the study

All figures recomputed by `reports/d1_stage06_release_retreat_20260929/_measure_release_retreat.py`
(sha256 `d8f411d8…`), not transcribed.

| Source | What it shows |
|---|---|
| `runs/evaluation/d1_d1_pool{1_seed881011,1_seed881021,2_seed882011,2_seed882031,2_seed882051}_home_20260928_001` | 20 home episodes at 5 frozen step-10 000 checkpoints: 1 credited by the registered endpoint, 5 held a placement for ≥5 rows with withdrawal omitted, 6 reached a release row at all |
| `POST_RELEASE_COMMANDS.json` | upward-command share after release: expert median 0.429 (min 0.409); students 0.000 in 5 of the 6 released episodes, 0.176 in the single success |
| `UPWARD_COMMAND_MAP.json` | the same policies do command upward elsewhere (whole-episode medians 0.104 / 0.362 / 0.338), so the primitive exists and the conditional is what is missing |
| `EXPERT_COHORT_SCORING.json` | 83 of 84 demonstration episodes satisfy the *registered* endpoint, separating ≈69–70 mm against a 45 mm term; release→retreat latency 13–18 rows |
| `ACTION_ENVELOPE.json` | 10 of 20 student episodes end on `Action leaves the development workspace`, 3 on `Unreachable action target`; every violation is `z-low` (descending 0.40–1.88 mm past the table plane), never `z-high`; 0 of 84 expert episodes ever leave the box |
| `MEASUREMENTS.md` §3 | in all 83 credited demonstrations the withdrawal-satisfied stretch is exactly 5 of 5 required rows — zero duration margin |

**Prior negative gates, stated plainly.** D1 pool 2 is a valid FAIL: 1 of 3 delivered policies
home-positive against a 2/3 gate, 1 of 12 episodes. Pool 1 is technically incomplete (2 delivered, 1
screened out, 3 interrupted) and is not a completed negative. The two-pool confirmation is
**NOT_ESTABLISHED** and unreachable (`MECHANISM_OR_ALTERNATIVE_PROTOCOL.md` §4.1). PushT V3 separately
missed its frozen +5 pp investment threshold. Neither candidate is being rescued by this charter.

## 2. Competing explanations and their different observable predictions

Same frozen weights, same held-out demonstrated frames, one comparison:

| | H1 — state-conditioning failure | H2 — segment never learned |
|---|---|---|
| Predicted retreat-direction agreement on **unseen** demonstrated post-release frames | comparable to the dense-phase control (≥ 0.70) | near chance (≤ 0.30) |
| Predicted agreement in dense phases (lower/approach), same model | ≥ 0.70 | ≥ 0.70 |
| Difference train-split vs held-out frames | small | small or negative |
| If true, what the next object is | execution/inference design: chunk aggregation, replanning cadence, observation alignment between recorded and served state. No new data, no retraining | data/objective design: a demonstration protocol whose retreat segment has margin, plus a sampling or loss change. Requires a new preregistration and training authorization |
| If true, what happens to CubePlace D1 | the candidate is worth exactly one re-execution of the *same* checkpoints under better inference, still negative as registered | the candidate closes negative; no re-execution |

Both explanations predict the observed closed-loop behaviour, which is why the traces are exhausted.

## 3. Intervention, control, and unchanged factors

- **Intervention (measurement, not treatment):** teacher-forced inference. Feed each frozen checkpoint the
  *demonstrated* observation at anchor frames inside the post-release window and read its predicted action
  chunk. No env step, no policy-issued action, no state feedback.
- **Control 1 (positive, within episode):** the same model at anchor frames in the demonstrated *lower*
  and *approach* phases, where the demonstrated action is downward. This is what licenses calling a
  retreat failure a conditional failure rather than a broken readout.
- **Control 2 (memorisation contrast):** the 13 training-split episodes (seen) versus the 64
  `cube_place_cohort_a` episodes plus the 6 m1 validation/test episodes (all never in any D1
  `sampling.episode_ids` — verified 0 overlap for all 12 runs).
- **Unchanged:** checkpoint weights and `state.pt` hashes (`FROZEN_OBJECTS.json`), `TaskSpec` so100-v1-dev,
  image preprocessing (`fixed_imagenet_mean_std`, 128×128), `chunk_size 16`, `action_steps 4`,
  `dim_model 128`, device `cuda`, the registered endpoint, and every D1 artifact.
- **Contracts:** observation = `observation.state` (6) + `cam_top`/`cam_side` (frames+1, 128, 128, 3), read
  from the bundle arrays and `trace.npz` (both layouts confirmed identical); supervision = the demonstrated
  `action` rows over the same 4-step horizon; no new field, no privileged simulator truth fed to the model.
  **Privileged-input guard:** object pose, contacts and goal pose are used only to *select* anchor frames,
  never as model input, so nothing leaks into the prediction path.

## 4. Endpoint, unit, diagnostics, exclusions, retries

- **Primary endpoint,** per (policy, anchor): retreat-direction agreement — predicted mean `dz` over the
  first 4 action rows is positive while demonstrated mean `dz` is positive, `dz` in normalised units,
  `|dz| > 0.05` counting as an upward row (the same cutoff that produced §1's numbers).
- **Unit of analysis: the policy (5).** Anchors are nested inside episodes inside policies. Report
  per-policy rates and episode-level dispersion; never pool 336 anchors into a fake sample size, and
  never claim power over 5 units.
- **Secondary diagnostics:** L1 error on the `dz` channel; agreement rate for the dense-phase control;
  train-vs-held-out difference; horizontal (x, y) agreement as a specificity check, so an "upward" result
  cannot be a general "predicts something different" artifact.
- **Exclusions: none.** Every selected anchor is scored; a model that errors on an anchor is reported as
  a technical failure of that cell, not dropped.
- **Technical retry rule:** retry ≤ 2 per cell only for a load/preprocessing error; a checkpoint whose
  `state.pt` hash or recorded identity differs from `FROZEN_OBJECTS.json` is a hard stop for that policy
  (technical incompleteness), never a re-explanation of the result. Any retry must be logged with
  timestamp in the probe report.

## 5. Data lineage and exposure

- Training pool: `datasets/m1_research_20260925_001`, bundle sha256 `563afa5719db42bf…`,
  dataset identity `1fcaa1f8332bf219…`, splits 13 train / 3 validation / 3 test, 19 usable episodes,
  source `simulation_expert`, attempt seeds 877000–877019.
- All 12 D1 runs trained on exactly the 13 train-split ids (`sampling.episode_ids == train`, verified per
  run), so validation and test are unseen.
- `runs/expert/cube_place_cohort_a` (64 episodes, run identity `0d1ff94e…`) shares **0** episode ids with
  the m1 bundle and **0** with any D1 training set → the primary held-out probe set.
- **New versus reused windows:** the probe reuses only recorded demonstration frames; it uses **no** env
  reset at all. The previously reused home profile 880300–880303 is not touched again. The fresh sealed
  block 886001–886016 (`RESET_BLOCK_AUDIT.json`: `clean: true`, zero collisions with 202 spent seeds) is
  reserved for §7's one contingency and is not spent by this charter.
- **Disclosure that survives all of this:** the probe is not independent data. Every frame comes from the
  same simulator, task contract and expert pipeline the policies were trained on. It can locate *which*
  mapping fails; it cannot establish competence, generalisation or efficacy.

## 6. Compute, cost, and stop rules

- **Bounded size, frozen here:** 5 policies × (64 held-out + 6 held-out + 13 contrast episodes) ×
  **4 anchors per episode** = 1 660 predictions; ≤ 2 000 cells including dense-phase controls.
- **Projected cost and its assumption:** I have **not** measured teacher-forced throughput. The only
  measured nearby quantity is home evaluation: 8.33–14.83 s per 4-episode run, 60.34 s for 20 episodes
  → 3.02 s per ≈140-row episode → ≤ 21.6 ms per row *including* env stepping and rendering. Using that
  as a deliberately conservative per-prediction bound: 2 000 predictions ≤ 44 s, plus 5 model loads
  (each inside the measured 8–15 s per-run envelope) → **projected ≤ 3 minutes of GPU wall time**,
  explicitly labelled a bound derived from a slower path, not a measurement.
- **Mandatory pre-flight:** the first act of the study is a single-window timing and sanity rehearsal
  (1 checkpoint, 1 anchor) whose measured cost replaces the bound above. If the measured projection
  exceeds 1 800 s, the anchor count is cut before any batch runs — never after seeing results.
- **Caps:** hard `--max-seconds 1800` compute and 3 600 s wall; GPU serial with the existing exclusivity
  preflight (no rendering, but the box is single-GPU and my own helper processes have starved pools
  before — keep them out); no other campaign runs concurrently.
- **Scientific stop rule:** exactly one pass, one read, five policies. No anchor-set replacement, no
  extra episodes, no threshold search on the observed agreement rates, no second block. If the read falls
  in the ambiguous band defined in §7, the question is closed as an information gap and nothing further
  is run on it.
- **Technical stop rule:** any `state.pt`/identity mismatch, any model-construction drift from the
  checkpoint's own `train_spec`, or ≥ 1 unresolved failed cell per policy → stop, report the defect, do
  not interpret the surviving cells.
- **Power honesty:** 5 policies is a routing decision, not an estimate. No confidence interval is
  claimed, no method comparison, no claim of superiority, and no statement that any of this is
  independent-data confirmation.

## 7. Outcome branches and what each authorises

| Branch | Observed pattern | Authorises | Does **not** authorise |
|---|---|---|---|
| A — H1 | ≥ 4/5 policies: held-out retreat agreement ≥ 0.70 **and** dense-phase control ≥ 0.70 | a design study on inference/execution (chunk aggregation, replanning cadence, served-state alignment), and one re-execution of the same 5 checkpoints under the frozen endpoint as a *sanity* check, still reported against D1's negative gate | any new demonstration collection; any retraining; any threshold change; calling D1 anything other than FAIL / NOT_ESTABLISHED |
| B — H2 | ≥ 3/5 policies: held-out retreat agreement ≤ 0.30 **and** control ≥ 0.70 | drafting a *new* preregistration whose demonstration protocol gives the retreat segment margin, with an explicit sampling/loss change | running it — training and collection need their own explicit instruction; treating the current 5 checkpoints as salvageable |
| C — memorisation-bound | agreement high on train-split frames and low on held-out frames, control ≥ 0.70 | reporting that the retreat is fitted, not acquired; the same remedy object as B, with the additional finding that the recipe overfits 13 episodes | conflating this with H1; any generalisation claim |
| D — no separation | control itself < 0.70, or agreement in the 0.30–0.70 band, or the read is dominated by technical failures | closing CubePlace's current candidate with an explicit information gap, and returning the branch to the planner | another diagnostic of the same shape; re-coding D1's endpoint to make the numbers look decided |
| E — technical incompleteness | preflight/checksum/identity failure before the read completes | a defect report and a repair proposal scoped to the probe code | interpreting partial cells; resuming by relaxing the guard |

No branch authorises a launch by itself, including branch A's sanity re-execution.

## 8. Implementation map, verification, and commands

**Files the probe needs (none written yet):**

| Path | Role |
|---|---|
| `extensions/manipulation_lab/scripts/d1_retreat_conditional_probe_20260930.py` | new: anchor selection, teacher-forced prediction, agreement scoring, JSON/CSV report |
| `extensions/manipulation_lab/tests/test_d1_retreat_conditional_probe.py` | new: CPU fixtures with an injected fake policy, so anchor bounds, the `dz` sign rule, the privileged-input guard and the branch table are load-bearing |
| `extensions/manipulation_lab/reports/d1_stage06_retreat_probe_20260930/` | new: outputs; the directory must not exist before the run |
| reused, unmodified | `learning.load_checkpoint` (checksum + identity verified), `learning.model`, `dataset.ChunkDataset`, `specs.TaskSpec`, `evaluation.identity/conditions` |
| deliberately untouched | `env.py`, `runner`, `trainer`, `evaluation.py`, every frozen run identity |

**Verified today (CPU, no GPU, nothing launched):**
- `evaluate --help` exposes exactly `--run --checkpoint --seeds --spatial --max-seconds --purpose --execute`.
- The intended research-evaluation command **without** `--execute` returns
  `__main__.py: error: Research evaluation requires --execute after launch authorization` — the
  authorization guard is live, and that refusal is the only execution performed.
- `load_checkpoint` raises on `state.pt` hash or identity drift (`learning.py:186-196`).
- Input compatibility confirmed by reading tensors: bundle arrays and `cube_place_cohort_a` `trace.npz`
  both give `observation.state (T+1, 6)`, `action (T, 4)`, `cam_top/cam_side (T+1, 128, 128, 3)`.
- Held-out status confirmed by set comparison against all 12 runs' `sampling.episode_ids`.
- The instrument this builds on is green: 34 scorer tests, 26/26 mutations caught, full lab suite 278
  passed + 83 subtests in a clean process window.

**Not verified, and therefore not offered as runnable:** the probe script does not exist, so any command
line for it is a specification. Its intended interface is

```
PYTHONPATH=src ./.venv-train/Scripts/python.exe \
  scripts/d1_retreat_conditional_probe_20260930.py \
  --checkpoints runs/training/d1_pool1_seed881011_20260928_001/checkpoints/step_010000 \
                runs/training/d1_pool1_seed881021_20260928_001/checkpoints/step_010000 \
                runs/training/d1_pool2_seed882011_20260928_001/checkpoints/step_010000 \
                runs/training/d1_pool2_seed882031_20260928_001/checkpoints/step_010000 \
                runs/training/d1_pool2_seed882051_20260928_001/checkpoints/step_010000 \
  --held-out runs/expert/cube_place_cohort_a --held-out-secondary datasets/m1_research_20260925_001 \
  --contrast-split train --anchors-per-episode 4 --max-seconds 1800 \
  --out-dir reports/d1_stage06_retreat_probe_20260930
```

written **not authorized**; implementing the script and its CPU tests is ordinary development and needs no
launch authorization, while running it on GPU does.

## 9. Literature question, bounded

No new broad search; reuse the existing r1–r6 reviews. One targeted check is warranted, and only if
branch A wins: whether the recognised remedy for truncated terminal segments in diffusion/ACT-style
policies is inference-side chunk aggregation/temporal ensembling rather than data augmentation. That
answer changes which comparator a follow-up would use. If branch B or C wins, the same question is
instead about demonstration-protocol design for short terminal behaviours, and must be asked before
writing a new preregistration. Under branch D no search is needed at all.

## 10. Claim limits and handoff

**Limits.** This is a diagnosis of five checkpoints on one task in one simulator, against one expert
pipeline. It supports no claim of nominal competence (1 of 20 episodes credited), no claim of spatial
generalisation, no claim that the endpoint is right or wrong as a matter of task design, no independent
confirmation, and no method novelty. The number of independent units is 5. D1's registered verdicts are
unchanged by every branch, including A.

**Handoff to the owner.** Decide one of: (i) authorise implementing and CPU-testing the probe (no GPU),
(ii) authorise the probe run itself under the §6 caps and a clean GPU window, (iii) take branch D now and
close CubePlace's current candidate, (iv) redirect. The planner should not be asked to re-derive §1–§5:
the numbers are reproducible from the evidence directory with the four commands in `MEASUREMENTS.md` §7.
Nothing was launched while writing this.
