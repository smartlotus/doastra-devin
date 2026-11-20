"""Run one frozen, outcome-independent four-root A2 shard."""

from qualification_process import publish, require
from native_qualification_worker import external_stop
import scoped_throughput_worker as core


def matrix(spec, evidence, native, environment, codec, mj, policy_factory, prepare_history, success, ambient):
    require(spec['mode'] == 'SCOPED_A2_PILOT' and len(spec['roots']) == 4, 'Frozen four-root scientific scope required')
    budget = native.PairBudget(evidence, spec, resume=False)
    roots = []
    for row in spec['roots']:
        if external_stop(spec, evidence):
            break
        directory = evidence/row['root_id']
        directory.mkdir()
        bound = dict(spec, engineering_root=dict(id=row['root_id'], order=row['candidate_order'],
                     reset_seed=row['reset_seed'], native_vector_sha256=row['native_vector_sha256']),
                     head_order=row['head_order'], arm_order=row['branch_order'], policy_seeds=row['policy_seeds'],
                     cut_control=row['cut_control'])
        completed = core.run_heads(bound, directory, native, environment, codec, mj,
            policy_factory, prepare_history, success, ambient, budget=budget)
        result = dict(root_id=row['root_id'], order=row['order'], split=row['split'],
                      cut_control=row['cut_control'], **completed)
        publish(directory/'ROOT_RESULT.json', result)
        roots.append(result)
        unknown = (len(completed['heads']) != 2 or completed['pending'] is not None
            or any(head['cut_status'] not in ('ELIGIBLE','INVALID_INITIAL','CAPTURE_ORIGINAL_NATIVE_FULL_SUCCESS',
                                             'CAPTURE_SELECTED_ACTION_OUTSIDE_ENVELOPE')
                   or any(branch['status'] in ('TECHNICAL_UNKNOWN','PAUSED') for branch in head['branches'])
                   for head in completed['heads']))
        if unknown:
            break
    return dict(roots=roots, heads=[h for root in roots for h in root['heads']],
                counts=budget.counts.copy(), pending=budget.value['pending'])


def execute(payload, process_directory):
    return core.execute(payload, process_directory, runner=matrix)
