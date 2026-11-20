# MX-01 / ACT_ADJACENT_TIME_MIX_V1

Owner: this independent MX chat, by R0 delegation on 21 October 2026. Only the
three `act_time_mix_20261021` directories are owned here. Mainline owns input
exports; public tooling owns shared credentials/resource records. Web work stays
paused. No shared HEAD/index, frozen run or other owner's source is changed.

R0 adopts proposal A E4 as a new hypothesis. Proposal B warns that historical MIX
has no uniquely bound meaning. This does not resolve the user's historical intent:
G05 `aligned_kd_executed_lanes_plus_full_horizon_bc`, the six-control Gaussian
`research/chunk_mixture/model.py` head, and F4 common-time execution loss are
distinct. F4 and Step4 negative/unconfirmed results remain closed and unchanged.

For a real episode with N actions, sample only 1 <= t < N. Current p(t,j) and
immutable theta0's q(t-1,j+1) refer to t+j. BC has j<16, t+j<N; pair has j<15.
Use real action2 dimensions, normalize each sample by its valid time count times2,
then average samples. g=.5p+.5q; Lpair=2*mean|g-a|. C0=Lbc and
C1=.9Lbc+.1Lpair. This is also |p-(2a-q)| supervision and can compensate in the
wrong direction or overshoot reference error. It is not ordinary smoothing or a
full native H16 TE training equivalence.

Both arms compute q from past observations only. Native `policy.model` receives
observations only in eval mode: z=0, no action posterior, dropout off, autograd on
for current p. Vision and all VAE encoder parameters are frozen; actual action
encoder/decoder and input/output/position projections train. Anchor is no-grad.
Do not call no-grad select_action/predict_action_chunk for training.

## First engineering loop

Use the existing qualified training root2036103000, N113, fixed anchors
[1,56,111,112], same production Dataset and diagnostic one-root statistics.
No additional independent data is claimed. Build an explicit independent native
ACT seed7101 engineering theta0, save it once and strictly load for both arms.
This is not the unavailable trained large96 final checkpoint. Same zero-state
AdamW, batch4, accumulation1, FP32, clip10, schedule250 cosine1e-5 to1e-6.
Per arm reference3 updates, full step2 checkpoint, original process exits, new
process repeats update3. Total8 optimizer API returns,8 current and8 anchor
forwards,8 backwards. Additional qualification forwards, if any, are separately
counted. Exact same-VM third-step full state/input/loss comparison is frozen.

Only provider-preserved and independently read-back checkpoints/evidence plus
exact endpoint release permit full MINIMAL_TRAINING_LOOP_PASS. A local result is
explicitly pending persistence/release. No new observer or global installation.
New contracts use NO_USER_CAP for artificial time/CU limits; actual provider
quota, balance, valid credentials, single writer and instance lifetime apply.

## Scientific successor (not executed by engineering qualification)

Same preregistered seed7101 trained large96 theta0; C0/C1 each250 updates, batch4,
AdamW1e-5/betas(.9,.999)/wd1e-4/clip10/cosine250 to1e-6. Base24 train-only stats,
matching batches, frozen vision/CVAE, z0 and dropout off. Six fixed development
roots times2 conditions times2 arms =24 rollouts, H16/query6/noTE. Need legal
checkpoint, data and complete package before execution. All12 pairs technically
complete, net>=2 successes, neither condition declines and both legal rates>=.95
is a development signal only; otherwise a valid negative outcome. No automatic
grid, extra seed, confirmation tuning or single-arm completion claim.
