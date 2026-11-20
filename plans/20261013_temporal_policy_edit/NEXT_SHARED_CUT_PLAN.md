# Next mechanism: isolate the first residual at a common physical cut

Status:prospective next design,not executable/frozen/launched. The20-episode temporal run is COMPLETE and closed.

## Evidence and decision value

Head6102/reset20310020's sequence arm used corrections at150/168 versus old hard122 active calls,yet all1001 block/yaw samples were byte-identical. Block motion stopped at166,before the second correction. Repetition is not necessary for that failure. The successful contemporaneous stateless control has no intervention and reproduces the old base exactly;however,its incoming state/features differ from the failed branch before150. Existing data cannot uniquely attribute harm to the first correction.

## Proposed exact study

Replay the saved sequence6102/20310020 action prefix through150 using the already pinned initial physical state. Capture one new,healthy two-frame observation and complete simulator state at that cut. This is a newly rendered common development bank;it is not claimed to reconstruct all old RGB or to be a new teacher-labeled dataset.

Three branches,all from identical cut physics and the exact same banked first input:

1. Base:unchanged frozen6102 head.
2. One-chunk:apply the frozen hard residual to the first six-action chunk only;thereafter base.
3. Persistent:existing stateless hard-self on every query.

Frozen weights,53-context residuals,old/self support,whitening,action normalization,H6 and simultaneous15mm/5deg remain. No privileged policy input,new reset,training or teacher denoising. Each continuation180 controls (ending by330),maximum30 queries/branch. Scientific90 calls plus12 replay=102 attempted forwards,zero teacher queries/optimizer updates. Time advisory,STOP/scoped resume effective. First input shared;later rendered windows are genuine branch-dependent observations. Recorded prefix is replay,not fresh policy generation.

The bank must qualify identical cut fingerprint and first-input checksum for all branches. Do not silently approximate full simulator state using block/joint positions alone. Actual common-bank serving/STOP-resume must be qualified before formal dispatch. Save complete first-window pixels,raw base/edited targets and per-step motion/contact,with existing atomic units/owners/TUI/BATs. No competing state tracker.

## Reading fixed before outcomes

Report all3 cells,first-chunk block/yaw/contact changes,and physical completion:

- Base succeeds,one-chunk fails:initial transplant can be harmful at this common bank;cannot generalize a population mechanism.
- Base and one-chunk succeed,persistent fails:later feedback/repeated correction is implicated at this bank.
- Base fails:the controlled incoming state itself is unresolved;do not claim first-transplant harm.
- All succeed or no difference:previous full-reset loss is not isolated by this fixed bank;close the study without choosing another cut.

Binary success is not the sole observation:motion in the first6/18 controls identifies whether the correction actually changes the implicated physical event. No seed/cut selection or threshold tuning after outcomes. New method development should follow whichever explanation is supported,rather than extending a closed suffix recipe.
