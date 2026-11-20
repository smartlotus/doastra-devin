"""Deterministic A2 operation ceilings for balanced design blocks."""

import argparse
import json

from prospective_strata import AGES, ARMS, EPOCHS


HORIZON = 1000
QUERY_INTERVAL = 6
PHYSICS_STEPS_PER_CONTROL = 50
ROOT_REPLICATES_PER_STRATUM = 4
HEADS_PER_ROOT = 2


def operation_ceiling(blocks, *, include_held_action):
    """Count one scheduled attempt per unit, assuming no early end.

    Renders use the native ledger's observation-window charge. Setup, resume
    overhead and any explicit recovery allowance need separate measurements.
    This calculation neither admits roots nor sets a runtime reservation.
    """
    if type(blocks) is not int or blocks <= 0:
        raise ValueError('A positive integer number of design blocks is required')
    if type(include_held_action) is not bool:
        raise ValueError('Explicit held-action arm choice required')

    parents_per_stratum = blocks * ROOT_REPLICATES_PER_STRATUM * HEADS_PER_ROOT
    branch_arm_count = len(ARMS) if include_held_action else len(ARMS) - 1
    strata = []
    for epoch in EPOCHS:
        for age in AGES:
            cut = epoch + age
            branch_controls = HORIZON - cut
            strata.append(dict(
                epoch=epoch,
                age=age,
                cut=cut,
                parents=parents_per_stratum,
                controls_per_parent=cut,
                parent_queries_per_parent=len(range(0, cut, QUERY_INTERVAL)),
                shared_cut_queries_per_parent=1,
                branches_per_parent=branch_arm_count,
                controls_per_branch=branch_controls,
                continuation_queries_per_branch=len(range(cut + QUERY_INTERVAL, HORIZON, QUERY_INTERVAL)),
            ))

    parents = sum(row['parents'] for row in strata)
    branch_restores = parents * branch_arm_count
    parent_controls = sum(row['parents'] * row['controls_per_parent'] for row in strata)
    branch_controls = sum(row['parents'] * row['controls_per_branch'] * branch_arm_count for row in strata)
    parent_queries = sum(row['parents'] * row['parent_queries_per_parent'] for row in strata)
    branch_queries = sum(row['parents'] * row['continuation_queries_per_branch'] * branch_arm_count for row in strata)
    controls = parent_controls + branch_controls
    return dict(
        design_blocks=blocks,
        planned_roots=parents // HEADS_PER_ROOT,
        maximum_primary_roots=sum(row['parents'] for row in strata if row['age'] <= 3) // HEADS_PER_ROOT,
        include_held_action=include_held_action,
        branch_first_attempts=branch_restores,
        charges=dict(
            controls=controls,
            capture_controls=parent_controls,
            branch_controls=branch_controls,
            physics_steps=controls * PHYSICS_STEPS_PER_CONTROL,
            renders=controls + parents + branch_restores,
            resets=parents,
            restores=branch_restores,
            active_queries=parent_queries + parents + branch_queries,
            shadow_queries=0,
            optimizer_updates=0,
        ),
        active_query_breakdown=dict(parent=parent_queries, shared_cut=parents, branch=branch_queries),
        strata=strata,
        runtime_measured=False,
        resource_bound=False,
        execution_enabled=False,
        automatic_replay=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('blocks', type=int)
    parser.add_argument('--include-held-action', action='store_true')
    args = parser.parse_args()
    print(json.dumps(operation_ceiling(args.blocks, include_held_action=args.include_held_action), indent=2))


if __name__ == '__main__':
    main()
