# Prospective method pilot: old-support margin residual policy editing

## Research question and method

The user requested a greater emphasis on scientific innovation after the numerical paper closeout. The next experiment therefore tests a behavior-changing adaptation instead of executing the earlier random-encoder comparison. N33 learned one known recovery while losing an old coupled completion; recovery B remained unsolved. The causal contribution of weight changes,data replacement and visitation was unresolved.

Freeze the N33 old-data control heads at actual AdamW3800 and the original task conditioning encoder. For each of the53 genuine recovery contexts,store the masked difference between its actually executed teacher label and the frozen head prediction. No gradient updates or new teacher queries are needed to incorporate this corrective information. At inference use the nearest recovery residual in standardized266-dimensional observation conditioning. Standardization uses the original945 training contexts alone,with per-coordinate standard deviation floored at0.001. Retained anchors are those945 contexts plus the archived old coupled-skill contexts.

Let d_new and d_old be nearest Euclidean RMS distances in that fixed coordinate system. The protected policy is

`a(z)=a_base(z)+g(z)*delta_nearest(z)*valid_lane_mask`,

where `g=0` if `d_old<=d_new`,otherwise `(d_old-d_new)/(d_old+d_new)`. Old support wins exact ties. The gate has no object-pose,success,contact-state or teacher input at deployment. Invalid unexecuted terminal labels never modify commands. In the protected region the output equals the frozen base exactly; this property applies to that region,not a guarantee about every old rollout. A changed rollout can still enter a different region.

Compare base,ungated residual and protected residual,using the identical two fixed optimizer-head instances6101/6102. These are already trained heads,not two new training cohorts. NN residual imitation and frozen-base refinement are established ideas; the empirical question is whether observation-support separation can retain the old skill while incorporating the demonstrated failure recovery. Novelty is not established by naming this combination.

## Fixed data and evaluations

Use the original qualified N33 recovery feature bank:53 contexts,313 physically executed labels,two teacher-induced paths of45/8 contexts. Only two contexts are original learner cuts. Do not describe this as53 independent failed-student states. The frozen control endpoints,all masks/normalization,old support and source SHA manifests are fixed before new outcomes.

Six policy instances (three arms,two retained heads) execute from the same three previously registered cuts: A/20300014 at600 with400 remaining controls,B/20300005 at600 with400 remaining,old coupled20292018 at870 with130 remaining. Eighteen continuations; physical initial fingerprints,full replay prefixes and first RGB/joint banks are identical to their source histories. Alternate state ordering across model instances. A later bank does not become a new random reset or independent confirmation.

All policies use H6 and first simultaneous15mm/5deg success. Policy actions are absolute planar targets. Prefixes use archived executed commands; only postcut calls count as new student forwards. Ceiling936 planned forwards plus200 recomputation allowance,1136 attempted calls total. Zero optimizer updates,zero new teacher sampling,zero new reset states. Elapsed time is advisory; STOP and exact committed-unit resume remain authoritative. Existing resource/owner/worker mechanisms are used.

## Fixed reading and predictions

The local recovery/retention signal requires protected policies to complete both recovery states with both heads,at least one baseline failure on each state,and no baseline-only old-skill success. Any other complete healthy matrix is `local_edit_not_established`; close this exact support/gate rule without choosing new seeds,expanding data or tuning the gate to the outcomes.

Gate necessity is separately tested:record whether protection avoids an old-skill loss actually observed under the same ungated residual. If ungated and protected have the same successful retention,the experiment does not show that this gate was necessary. If gating prevents useful recovery,observe the gate trajectory and support distances to identify overprotection. If ungated correction also fails,freezing parameters alone has not supplied the missing behavior. These interpretations do not uniquely diagnose representation aliasing,contact sensitivity or multimodal regression.

Save all predicted chunks,executed actions,gate weights,selected support index,distances,base predictions and live conditioning vectors. Compare recovery behavior,first commands,physical block motion and old-skill retention separately. Do not replace them with an aggregate score that hides a recovery gain and a retention loss. Full-serving RGB pixels are not all retained; hashes/health remain. Pure source-bank fitting or an anchor-identity proof is not closed-loop learning.

## Next budget and innovation boundary

If a local signal is obtained,prepare a prospective fresh full-reset comparison and necessary ablation before claiming generalized method improvement. This pilot does not open a confirmation pool by itself. If it fails,close it and use the actual behavior to choose a distinct intervention; do not declare the residual/retrieval family ineffective. The current publication manuscript remains an audited empirical draft while method research proceeds. New method results are not silently pooled into original P1 statistics.

No RL,other task,real robot,public release or journal submission is included. The existing separate N34 first-block diagnostic and other chats' files are not modified or repeated.
