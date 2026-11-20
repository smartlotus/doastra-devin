# pi0 minimal engineering loop

Owner: Codex chat `01a15efa-5115-7262-9b5e-9f2796bd831e`.
Scope: this plan directory, `research/pi0_min_train_20261021`, and
`reports/pi0_min_train_20261021`. Shared HEAD/index and environments stay owned
by their existing writers. Source proposals are under `webhelp/old/`.

Question: can actual pretrained pi0 perform three optimizer updates on a real,
semantically valid PushT minibatch and reproduce update three in a fresh process
from a complete step-two checkpoint? This is an engineering question. There is
no behavior evaluation, new data claim, formal training or method claim.

Selected backend: LeRobot 0.4.4 action-expert-only, not JAX LoRA. Preserve
gemma_2b/gemma_300m and internal 32D projections. Frozen PaliGemma, trainable
expert and five native projection families. BF16 native mixed precision,
gradient checkpointing, no compilation. Hardware must support BF16; no silent
T4/FP16/quantization fallback. An A100 with sufficient host memory is preferred.

Input: previously qualified simulation expert root2036103000. Original immutable
array identities, source contract and real 10Hz timestamps are verified before
extracting anchors0/56/112. There are 113 executed actions and114 observations.
Two raw RGB224 cameras, five joint angles in radians, two absolute XY targets in
meters, label shift0, H16, execution6. Valid target counts16/16/1. Statistics use
all113 unpadded rows of this root only; this is explicitly not base24 and not a
fair model comparison. No formal pool gate is changed. New independent roots0.

Processor: fixed newline-terminated task text; exact PaliGemma tokenizer revision
and local asset hashes, right padding48. Raw camera values become [0,1] once;
native pi0 maps them to [-1,1]. State/action each normalized once by stored
mean/std. Loss is per-sample sum over true XY and valid times divided by
2*valid_count, then batch mean. Padded action targets are zeroed before native
flow input to prevent arbitrary tail targets influencing valid predictions.

Training: seed721021; microbatch1, accumulation1, effective batch1. AdamW
lr2.5e-5, betas(.9,.95), eps1e-8, weight_decay.01, clip1; fixed three-update
cosine schedule to2.5e-6, warmup0. Three main forward/backward/optimizer calls
plus one replay call: actual total4. Save step0/step2/step3 and replay-step3,
including trainable tensors, exact frozen base reference and hashes, optimizer,
scheduler, RNG, cursor, counts, processor/input/config/source identity. Save
only at complete optimizer boundaries. Retain all completed generations.

Replay: terminate main process, reconstruct/load exact base in a new process on
the same VM, restore step2 and recompute anchor112. Registered tolerances before
execution: exact next-input hash and counters, identical parameter groups and
frozen hashes; float tensors rtol1e-5/atol1e-6 for loss, trainable parameters and
optimizer/scheduler state. Integer and RNG state exact. No post-result relaxation.

Resource authority: USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016 plus current
PARALLEL-MIN direct user instructions. New user wall/CU caps NO_USER_CAP; day and
request cutoffs NOT_APPLICABLE. Provider actual quota, balance, device access and
instance lifetime remain applicable; SDK proxy-token TTL is not instance lease.
No idle rental. Source/config/processor/input prerequisites must pass before
allocation. Persistent UUID before assign, complete private SDK return before
alias, one guard, exact endpoint release, independent provider persistence and
readback. Public ABI is the existing RESOURCE_POLICY_ABI_20261021.md.

Stops: missing/gated tokenizer, unavailable pinned transformer replacements,
strict loading/identity failure, OOM, nonfinite loss/gradient, no real parameter
change, frozen drift, invalid input, checkpoint/replay discrepancy, provider or
storage failure. Preserve precise failure and costs; no identical failed rental.
Local config/tensor/input checks do not establish full model qualification.
