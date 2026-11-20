# Supervised action-effect prediction: fixed offline development test

The shared-cut3 controlled result isolates one harmful initial residual. This implements the preceding NEXT_ACTION_EFFECT_PLAN.md,not another nearest-gate/suffix variation. Latent dynamics and residual refinement have prior art;an offline predictive result alone is not novelty or unassisted effectiveness.

## Inputs and split

Compile the120 raw-audited full-reset episodes from local_policy_edit_fresh_20261013. Input is cached genuine266-dimensional conditioning,whitened by the original bank,and12 proposed normalized absolute action targets. No evaluator pose,contact,current error,reset ID,outcome or future observation enters the network.

Label is the actual change in log(1+max(dxy/15mm,yaw/5deg)) over the at-most6 executed controls until the next replan or first task success. Preserve terminal lengths/masks;full proposed targets remain proposal inputs. Early-stop outcomes are real truncated executions,not invented6-step continuation. Every episode's actions/physics/proposal/receipt checksum is reopened before compilation.

All six policy instances for reset20310020 are excluded entirely. Of the remaining19 reset IDs,first3 sorted are validation,rest16 training. All arms and actor heads of a reset stay in the same split. Pin exact IDs,counts,arrays and source SHA before training. Additional learner-transition/physical supervision is separate from the original24 teacher demonstrations.

Only training labels determine normalization:mean and population standard deviation floored at1e-3. Conditioning/action normalization is unchanged. No extra recovery/teacher data is added to this version. The controlled bank is a held-out developmental pair,not independent scientific confirmation.

## Frozen algorithm and limits

Single MLP278→128→128→1,LayerNorm/GELU,seed6101,AdamW3e-4/zero weight decay,batch128,exact2000 successful updates,normalized SmoothL1 beta0.05. Hierarchical sampler selects training reset uniformly then one transition uniformly. No actor/encoder gradient,RL return or Bellman target. No scheduler,validation endpoint selection,grid or added seed.

At most2016 attempted optimizer calls,allowing16 unfinished-call replays;successful update target remains2000. Attempts count before computation;STOP does not reset it. Save full model,optimizer,step,sampler/Python/NumPy/Torch/CUDA RNG and identity at every10 updates and on STOP. Pause can be requested anytime;response at one update boundary,exact committed updates resume. Atomic checksum pointer retains previous full checkpoint. Time advisory;manual global/scoped STOP binding.

Training and predictive evaluation must use NVIDIA RTX5060Laptop CUDA:0;actual model/tensor identities checked,no CPU/integrated GPU fallback. No formal rendering or rollout in this experiment;earlier rendering identity is retained as history,not a new claim. CPU data/audit and8-update native qualification are engineering work separated from the2000 formal updates.

## Fixed endpoint reading

Report micro and reset-macro RMSE/MAE for the3 validation resets versus explicit zero-change prediction;primary is **reset-macro RMSE** to avoid episode-length weighting. This resolves the earlier plan's unspecified validation weighting consistently with equal-reset sampling,before any predictor outcome.

Score the two held-out shared-bank base/one first proposals using their identical observation. Delta is predicted corrected label minus predicted base label;larger change is worse. Require delta≥1e-3.

Admit only if reset-macro RMSE is strictly below zero-change baseline AND the held-out harm pair is correctly ranked. Reading offline_action_effect_signal or offline_action_effect_not_established. A PASS only admits a separately qualified closed-loop design;does not automatically allocate a new rollout matrix. On failure close this2000-update prototype without tuning,extra updates,seeds,data or held-out correction leakage.

Save per-transition validation predictions/labels/IDs and exact held-out inputs/predictions for independent numerical reproduction. Actor endpoints and all original negative runs remain unchanged. Native continuous8 updates versus4+exact-resume4 must match model/optimizer/RNG and preserve attempt counts;qualification never examines validation or held-out outcomes. Fresh method confirmation/closest-method claims remain future work under new contracts.
