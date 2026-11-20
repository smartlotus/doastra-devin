# Prospective P1 supplement: the same teacher under DDIM25

## Question and competing readings

Does the compact FTE capability--generation-cost tradeoff remain informative when the original teacher uses a fixed accelerated sampler? The current paper compares against DDPM100, so a large ratio alone cannot establish a competitive deployment frontier. A DDIM25 recipe might retain high capability at much lower generation time, might lose capability, or might expose technical incompatibility. All outcomes change the interpretation of the existing cost comparison; none requires tuning the student or chasing a significance threshold.

## Fixed intervention and evidence scope

Use the original teacher weights and preprocessing with DDIMScheduler,25 evaluations,eta0. Preserve raw16[1:7],H6,two frames/two cameras,absolute XY targets,1000 controls,simultaneous15mm/5deg success and the100 physical reset states already committed by P1. Use the same episode seeding and global torch.randint/reseed serving procedure as original P1. Different schedulers consume different subsequent RNG draws: this is a sampler-recipe comparison, not an equal-noise experiment or an isolated NFE causal effect. Save every actual raw16 sequence, served slice, query seed and genuine input pixels/joints. Initial full physical arrays and archived terminal actions remain auditable. Zero training, no new reset pool, no student/checkpoint selection, no other-task work.

The old FTE/DDPM100 results supply paired contextual comparisons. Because P1 outcomes have already been inspected, this later retained-pool comparison is not new independent confirmation. No repeated seed/scheduler/horizon choice follows an unfavorable result. DDIM25 was specified before these new outcomes.

## Work counts, interruption and control

100 valid episodes; at most16700 base serving calls,200 additional attempted calls reserved for a technical interrupted-episode recomputation,111 separate cost calls (one first,10 warmup,100 measured). Total ceiling17011, with evaluation ceiling16900. Attempts are debited before sampling; successful and unsuccessful costs remain. A failed uncommitted episode is not a policy failure. Completed units are immutable and checksum-verified on resume. Additional retries cannot exceed this fixed allowance; exhaustion preserves the exact run and is a work-budget condition, not a scientific negative.

Elapsed time is advisory, nominal about1--2hours pending measured DDIM25 throughput. Manual STOP is authoritative. During an episode it is displayed as pending; the current episode finishes and commits before pause, at a known bound of at most1000 controls/167 calls. The short cost probe is another finite commit unit. This preserves valid work and avoids spending another teacher episode merely because the user pauses. An abrupt process failure can require recomputing only its uncommitted episode/probe and consumes the reserved attempts. No promise of arbitrary machine-instruction or zero-recomputation recovery is made.

Reuse project owner/PID+creation checks,detached worker,ProjectLock,GPU admission and PIPELINE_STATE. Observers are read-only and Q closes only the monitor. Launch and resume are distinct, bound to runs/paper_sampler_20261012. A completed run cannot be reopened; no lock/hash/old gate is manually altered. Global STOP remains effective. No five-minute assistant polling automation is introduced.

## Acceptance and reporting

Before freeze, use an already evaluated engineering reset for two12-control native runs with real DDIM25: continuous versus STOP requested after first query, finish-and-commit the episode, exact resume and skip its committed unit. Compare all recorded actions/physical traces and their hashes; count attempts, reject changed sources/budgets and compare raw slice with executed actions. These engineering runs are not scientific test outcomes. The111-call formal cost probe uses the same first training observation window as P1 and records synchronized raw-input-to-six-action CPU-array latency,loading/first-call,parameters and initialization peaks. Rendering/motion/scheduling remain excluded.

After all100episodes and cost complete, recompute first attainment,initial pairing,raw lanes,queries,allattempts,endpoint/scheduler identity,success rates and paired discordances. Report the entire matrix and the revised speed/capability comparison. A lower speed ratio is a finding to retain. No named paper result or accepted high-quality status is assumed from this plan or code.

Authorization: user's active2026-10-12 publication goal explicitly permits supplementary experiments when evidence/data are insufficient. It does not authorize journal submission,public release,real robots or CubePlace. Scientific and human-author readiness remain separate.
