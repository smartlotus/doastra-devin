"""Contract checks for the P2 terminal-residual stage, decidable without loading torch weights.

`residual_training._base_lineage` owns the check that needs the checkpoint payload (does the stage spec describe
the student it attaches to). Everything assertable from the frozen contract alone lives here, so an unregistered
budget, a widened feature list or an evaluation arm that still carries the analytical corrector is refused before
a worker is ever spawned.
"""
from pathlib import Path

from .residual_training import LINEAGE_FIELDS, RESIDUAL_SCHEMA
from .runtime import Blocked
from .storage import ROOT, file_hash, inside, read_json
from .terminal_residual import FEATURE_NAMES, PERMITTED_FEATURES, VERSION, validate as validate_residual

#: The stage spec may not re-describe the student. These are inherited from the base checkpoint, not chosen here.
INHERITED_BASE_VALUES = {'chunk_size': 16, 'action_steps': 4, 'dim_model': 128, 'encoder_layers': 2,
                         'task_reference': 'goal_position_v1', 'control_memory': 'executed_target_v1',
                         'sampling_mode': 'uniform'}
DECISIONS = ('HEAD_TRAINING_FAILED', 'NO_SIGNAL', 'DEVELOPMENT_SIGNAL', 'REGRESSION_BLOCKED')


def _evidence(value):
    """Closed-cycle evidence may live in the lab or in the project reports tree, nowhere else."""
    path = Path(value)
    path = path if path.is_absolute() else ROOT / path
    resolved = path.resolve()
    for allowed in (ROOT, ROOT.parents[1] / 'reports'):
        if resolved == allowed or allowed in resolved.parents:
            return resolved
    raise Blocked('P2 evidence path escapes the lab and the project reports tree: ' + value)


def validate_plan(p):
    """Refuse any P2 contract that changed its caps, its unit shape, its privilege list or its references."""
    if p['operation_kind'] != 'cubeplace_residual' or p['automatic_additional_budget']:
        raise Blocked('P2 operation scope changed')
    if (p['episode_cap'], p['active_cap_seconds'], len(p['initial_states']), len(p['models'])) != (10, 1200, 10, 1):
        raise Blocked('P2 frozen budget, coverage or model set changed')
    training = p['training']
    if training['purpose'] != 'development_only':
        raise Blocked('P2 head training must stay development_only')
    if not 1 <= training['updates'] <= 1000 or not 1 <= training['max_seconds'] <= 600:
        raise Blocked('P2 head training exceeds the development profile caps')
    mismatched = {name: (INHERITED_BASE_VALUES[name], training.get(name)) for name in LINEAGE_FIELDS
                  if training.get(name) != INHERITED_BASE_VALUES[name]}
    if mismatched:
        raise Blocked('P2 stage spec does not inherit the frozen student lineage: ' + str(mismatched))
    if p['new_training_updates'] != training['updates']:
        raise Blocked('P2 must declare exactly the head updates it will run')
    if p['teacher_action_queries'] != 0 or p['new_expert_data'] != 0 or p.get('new_evaluation_expert_data') != 0:
        raise Blocked('P2 spends no teacher queries and collects no expert data')
    if validate_residual(p['residual']) != p['residual'] or p['residual']['version'] != VERSION:
        raise Blocked('P2 residual contract is fixed; no threshold scan')
    if p['permitted_features'] != list(PERMITTED_FEATURES) or p['feature_names'] != list(FEATURE_NAMES):
        raise Blocked('P2 permitted-feature contract changed; a privileged channel is being introduced')
    if p['head_schema'] != RESIDUAL_SCHEMA:
        raise Blocked('P2 head training schema changed')
    units = p['units']
    kinds = [u['kind'] for u in units]
    if kinds.count('residual_training') != 1 or kinds.count('evaluation') != 1 or len(kinds) != 2:
        raise Blocked('P2 is exactly one head-training unit and one unassisted evaluation arm')
    if sum(u['active_cap_seconds'] for u in units) > p['active_cap_seconds']:
        raise Blocked('P2 unit budgets exceed the registered stage')
    head_unit = next(u for u in units if u['kind'] == 'residual_training')
    arm = next(u for u in units if u['kind'] == 'evaluation')
    if 'feedback' in arm or arm.get('execution_steps', 4) != 4 or arm['episode_cap'] != len(p['initial_states']):
        raise Blocked('P2 evaluation arm must be unassisted and cover the ten paired states')
    if arm['terminal_residual'] != head_unit['id']:
        raise Blocked('P2 evaluation arm must consume the head this stage commits')
    if not head_unit['run'].startswith('.runtime/training/') or arm['run'].startswith('.runtime'):
        raise Blocked('P2 head run must live under the development training root and the arm run beside the other arms')
    if len({u['run'] for u in units}) != 2 or len({u['id'] for u in units}) != 2:
        raise Blocked('P2 unit identities overlap')
    models = {(m['arm'], m['seed']) for m in p['models']}
    if models != {('B', 886102)}:
        raise Blocked('P2 covers only optimizer seed 886102; 886101 never grasps and stays closed separately')
    if any(u['model'] != 'B_886102' for u in units):
        raise Blocked('P2 units must bind the single registered model')
    from .placement_feedback import validate
    references = {(u['model'], validate(u['feedback'])['mode']) for u in p['reference_units']}
    if references != {('B_886102', 'baseline'), ('B_886102', 'xy_only')} or len(p['reference_units']) != 2:
        raise Blocked('P2 references must be the closed P02 unassisted baseline and the P03 assisted arm')
    if any(u.get('read_only') is not True for u in p['reference_units']):
        raise Blocked('P2 references are read-only records')
    for key in ('closed_P02_results_manifest', 'closed_P03_results_manifest'):
        path = _evidence(p[key])
        if not path.is_file() or file_hash(path) != p[key + '_sha256']:
            raise Blocked('P2 upstream closed evidence changed: ' + key)
    if set(p['decision_table']) != set(DECISIONS):
        raise Blocked('P2 decision table must register all four branches before any number exists')
    if not p['primary'].startswith('residual_unassisted'):
        raise Blocked('P2 primary contrast must be the unassisted trained student')
    if p['unit_kind_contract'] != {'residual_training': 'head', 'evaluation': 'unassisted_arm'}:
        raise Blocked('P2 unit kind contract changed')
    return p


def head_unit(plan):
    return next(u for u in plan['units'] if u['kind'] == 'residual_training')


def committed_head(plan):
    """The evaluation arm consumes exactly the head this stage committed, never a directory guess."""
    report = read_json(inside(head_unit(plan)['run']) / 'TRAINING_REPORT.json')
    if not report.get('complete') or not report.get('head'):
        raise Blocked('P2 evaluation requires the committed residual head')
    path = inside(report['head'])
    receipt = read_json(path / 'head.json')
    if receipt['schema'] != VERSION or receipt['spec'] != plan['residual']:
        raise Blocked('P2 committed head does not match the frozen residual contract')
    return path
