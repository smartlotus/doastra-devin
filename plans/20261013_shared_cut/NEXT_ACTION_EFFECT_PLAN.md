# Next method prototype: supervised action-effect arbitration

Status:prospective next implementation,not trained,frozen or launched. The shared-cut3 experiment is COMPLETE and closed. The active publication Goal permits continued bounded PushT research;all GPU work must use verified NVIDIA CUDA:0.

## Evidence and competing explanation

At the identical cut/input/prediction,the frozen base finishes in3 controls;one1.41--5.82mm residual changes yaw to7.145deg after the same3 controls versus base4.590deg and fails180 controls. Persistent correction is unnecessary for that loss. Student finishing competence exists;nearest visual/proprioceptive support does not guarantee compatible action effect.

Question:can archived legitimate observation/action transitions predict whether a proposed correction helps short-horizon task progress? A learned compatibility score differs from chronological replay or tuning residual amplitude. It is not automatically novel. [DINO-WM](https://dino-wm.github.io/) already models action-conditioned visual dynamics on frozen features;[Policy Decorator](https://policydecorator.github.io/) already refines frozen policies with residual learning. This proposal uses supervised one-hop transition scoring and fixed candidate selection,no RL/policy gradient/Q-learning/bootstrap or actor retraining. Published scores are not numerical comparators for this simulator.

## Data and held-out test

Start from the120 completed fresh-reset episodes with saved genuine266-dimensional conditioning,served six-target chunks and raw physical trajectories. Use the full proposed chunk as an input and the actually observed next-replan/earliest-success transition as a label. Terminal3-control success is a real early-stop outcome of the proposal,not fabricated6-control execution or copied teacher labels. Preserve executed lengths/masks and source hashes.

Exclude every reset20310020 record from training/validation;the controlled common-bank harm is a held-out developmental diagnostic. Among the other19 eligible resets,reserve the first3 sorted identifiers for validation and use the remaining16 for training,with all arms/heads of a reset grouped together. Materialize exact counts/IDs/receipt hashes before training. No new RGB or teacher supervision is inferred from missing pixels. Cached conditioning is legitimate model input,not a new complete image dataset.

If further existing teacher-recovery transitions are necessary,register them as a separate source before training;do not silently change this initial data set after a failed fit. Extra learner-transition/physical supervision must be disclosed separately from the original24 teacher trajectories.

## Fixed first prototype

Inputs:original fixed whitening of z (266) and shared action normalization of the proposed six2D targets (12),total278. No object pose,contact,outcome,reset identifier or current ground-truth error at deployment.

Label:change in log(1+max(dxy/15mm,yaw_error/5deg)) over the actually observed at-most6-control interval/first task success. This is short-horizon progress,not a changed success criterion or long-horizon return.

One prospective critic,initialization/sampler seed6101,278→128→128→1 MLP,LayerNorm/GELU,AdamW lr3e-4,zero weight decay,batch128,exact2000 updates,normalized SmoothL1 beta0.05. Original actors6101/6102 and residual bank remain frozen. Sampling first chooses a training reset uniformly,then one of its transitions uniformly so1000-control stalls do not win solely through record count. No validation endpoint selection,coefficient/grid/seed search.

Checkpoint optimizer,model,sampler and all RNG states at bounded update boundaries;elapsed advisory. NVIDIA model/tensor identities verified before updates. Data validation/numerical audit may use CPU;training/inference/rendering use the discrete GPU.

## Offline admission before any new rollout matrix

Compare validation RMSE/MAE against the explicit zero-change predictor and report per-reset errors. Independently score the held-out common-bank base and one-corrected first chunks using their identical observation. The corrected action must have a predicted worse change than base by at least1e-3,matching the controlled local direction.

Admit a new closed-loop design only if validation RMSE beats zero-change and the held-out harmful pair is correctly ranked. Otherwise close this2000-update prototype without more updates,seeds or data added to repair its reading. An offline PASS only establishes a predictive diagnostic,not unassisted task improvement or novelty.

If admitted,candidate generation is fixed:base versus full nearest stored residual,including old-support-wins states. Choose residual only when predicted progress is better by1e-3;ties preserve base. Do not query evaluator truth at deployment. Fresh closed-loop comparison/ablation requires a separately prepared/frozen bounded contract and a new unused reset pool,not this20-reset development set. Report all failures and actor-seed effects separately.

## What this budget changes

Success would show that observation-action effects contain information the distance gate ignored,and justify a behavior experiment that can address both missed coverage and first-transplant harm. Failure would point to insufficient transition coverage or predictive representation rather than justify another nearest-distance recipe. Method generalization,closest-method comparison and publication significance remain separate unresolved steps.
