from pathlib import Path
import time
from research.skill_recovery import common
from research.banked_rotation import config
from research.p1_closeout.runtime import Budget, Paused

GRANT = config.RUN / 'operational_addenda/time_policy_001.json'
PROOF = common.ROOT / 'reports/banked_rotation_20261012/TIME_POLICY_ACCEPTANCE.json'


def sources():
    out = {}
    for folder in ('research/banked_rotation_extension','operations/banked_rotation_extension'):
        for p in (common.ROOT / folder).glob('*'):
            if p.suffix in ('.py','.ps1'):
                out[str(p.relative_to(common.ROOT))] = common.sha256_file(p)
    for p in common.ROOT.glob('*N26弹性续跑*.bat'):
        out[p.name] = common.sha256_file(p)
    return out


def validate_grant(grant, cfg):
    if grant['schema'] != 'n26-advisory-time-addendum-v1' or grant['run'] != str(config.RUN) or grant['original_contract_digest'] != cfg['digest']:
        raise ValueError('time-policy addendum identity mismatch')
    if grant['policy'] != 'elapsed_time_advisory' or not grant['direct_user_authorization']:
        raise ValueError('explicit user time-policy authorization missing')
    if grant['teacher_calls_cap'] != cfg['max_teacher_calls'] or grant['episodes'] != cfg['episodes'] or grant['continuation_steps'] != cfg['continuation_steps']:
        raise ValueError('scientific work budget changed')
    if grant['adapter_sources'] != sources() or common.sha256_file(grant['verification_file']) != grant['verification_sha256']:
        raise ValueError('advisory-time adapter or verification changed')


def load_grant():
    cfg = config.load()
    config.validate(cfg)
    grant = common.read_json(GRANT)
    validate_grant(grant,cfg)
    return grant


class AdvisoryTimeBudget(Budget):
    """Preserve accumulated elapsed time; only STOP is a time-loop stop."""
    def __init__(self,run,cap_hours):
        grant = load_grant()
        if Path(run).resolve() != config.RUN / 'evaluation':
            raise ValueError('advisory addendum applies only to exact N26 evaluation')
        super().__init__(run,cap_hours)
        self.state.update(time_limit_policy='advisory_only',hard_time_cap=False,
            time_policy_addendum_sha256=common.sha256_file(GRANT))

    def tick(self):
        now = time.perf_counter()
        self.state['spent_seconds'] += now-self.last
        self.last = now
        common.write_json(self.path,self.state)
        scopes = [self.run,*[p for p in self.run.parents if p.is_relative_to(common.ROOT)]]
        if any((p/'STOP').exists() for p in scopes):
            common.write_json(self.run/'PAUSE_REQUEST.json',{'updated_utc':common.now_utc(),
                'spent_seconds':self.state['spent_seconds'],'boundary':'at most one teacher query or six executed actions',
                'reason':'manual scoped STOP, preserved under advisory time policy'})
            raise Paused('pause requested')
