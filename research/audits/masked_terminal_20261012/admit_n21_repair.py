"""Append an admission after verified native replay; retain the original run."""
from research.skill_recovery import common
from research.terminal_horizon import config as original
from research.terminal_horizon_repair import config as repair
from research.g2_diagnostic.control import dispatch_alive, launcher_alive

def main():
    cfg=original.load();original.validate(cfg)
    run=original.RUN;state=common.read_json(run/'PIPELINE_STATE.json')
    if common.owner_alive(run) or dispatch_alive(run) or launcher_alive(state):
        raise ValueError('original owner still live')
    if state['status']!='FAILED' or state['last_error']!='ValueError: N21 prefix drift: ee_xy':
        raise ValueError('repair only admits the recorded prefix failure')
    if (run/'STOP').exists() or (run/'PAUSE_REQUEST.json').exists():
        raise ValueError('manual pause retained; do not automatically resume')
    ticket=common.ROOT/'reports/terminal_execution_diagnostic_20261012/NATIVE_REPAIR_VERIFICATION.json'
    if common.read_json(ticket)['status']!='PASS':raise ValueError('native replay not verified')
    ledger=common.read_json(run/'evaluation/budget_ledger.json')
    if ledger['cap_seconds']!=1200 or ledger['spent_seconds']<109.2605906:raise ValueError('original budget changed')
    path=repair.REVISION
    if path.exists():raise ValueError('append-only revision already exists')
    report={'schema':'n21-prefix-runtime-admission-v1', 'contract_digest':cfg['digest'],
        'reason':'restore contract-required 600-action replay before five-lane policy continuation',
        'original_sources':cfg['sources'],'runtime_sources':repair.sources(),
        'verification_path':str(ticket),'verification_sha256':common.sha256_file(ticket),
        'scientific_inputs_changed':False,'budget_changed':False,
        'original_budget_spent_seconds':ledger['spent_seconds'],
        'original_failed_state':state,'failed_dispatch':common.read_json(run/'DISPATCH.json')}
    common.write_json(path,report)
    repair.validate(cfg)
    print('N21 APPEND-ONLY REPAIR ADMITTED; ORIGINAL RUN/BUDGET RETAINED')

if __name__=='__main__': main()
