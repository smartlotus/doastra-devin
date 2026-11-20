# Executor Tasks — N8 Schedule/Replication Closure

This is a planning handoff. The current operator keeps the already authorized N8 chain.

## Already complete

- v4 PF repairs and all twelve N7 comparisons.
- N8A: same 1000 updates, schedule horizon 4000, results 9/148 and 5/148.
- References: N6D d24 = 4/148, 4/148; N6F = 6/148, 18/148.

Do not redo those experiments.

## Current work

N8B1000 is running on new seeds 4301–4304; N8B4000 is next in the registered chain. Do not modify shared runtime dependencies, seeds or budgets.

## Required analysis preparation

1. Fix output routing: the two PF-2 wrappers currently target the same package/pf2 and fixed filenames. Use separate contrast directories; never --overwrite.
2. Register index entries for all contrast outputs.
3. Audit frozen schedule/input identities for D=(1000,1000), S=(1000,4000), F=(4000,4000).
4. Analyze S−D and F−S per old seed, with the old combined F−D as reference. Label the new decomposition as exploratory and check telescoping arithmetic on the same valid set.
5. Freeze reporting rules for the four new within-seed N8B recipe differences before final outcomes are interpreted.
6. After both lengths complete, report all four model-level differences and their descriptive spread. Do not use 592 episode pairs as 592 training replicas.
7. Run the frozen sixteen cross-seed comparisons separately. They describe checkpoint variability, not the recipe intervention.
8. Build one new write-once final package and update the English manuscript.
9. Stop after authorized scope. No automatic N9 or extra training.

## Main interpretation boundary

N8B still changes both total updates and cosine horizon. Schedule-only evidence exists for two old seeds, not the four new seeds. All current evaluations share a development home window. No claim of independent data cohorts, new spatial generalization or universal architecture superiority follows.

Full tasks, file boundaries, budgets and acceptance criteria: NEXT_TASK_PLAN.md.

