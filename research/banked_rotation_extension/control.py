from pathlib import Path
import argparse
import sys
import time
from research.skill_recovery import common, cycle_control
from research.banked_rotation import config, control as original, runner
from research.g2_diagnostic import control as shared
from research.baseline_stability.control import spawn_detached
from research.followup_suite.resources import lab_busy
from research.p1_closeout.runtime import Paused, progress
from research.p1_closeout.monitor import snapshot as base_snapshot
from . import policy

USER_REQUEST = ('不用在意时间限额的问题。你不觉得现在你的设计时间限额设计得非常不灵活、非常死板吗？'
    '有些情况单纯是因为资源占用太多了，导致跑不完。这只是没有跑完，只是跑得慢而已，跟具体的项目失败，'
    '或者那种严格的失败是没有关系的。得区分这些情况。进行重新设计机制')


def stopped():
    return [str(p/'STOP') for p in (common.ROOT,config.RUN,config.RUN/'evaluation') if (p/'STOP').exists()]


def authorize_and_resume(note):
    run=config.RUN;cfg=config.load();config.validate(cfg)
    if not note:
        raise ValueError('explicit resume note required')
    with common.worker_session(run/'control',stage='N26 user-authorized advisory-time resume'):
        status=shared.status(run)
        if status['owner_alive'] or status['dispatch_alive'] or status['launcher_alive'] or common.owner_alive(run/'evaluation'):
            raise ValueError('original N26 owner still alive')
        if status['status']=='COMPLETE':
            raise ValueError('completed N26 cannot be resumed')
        if stopped():
            raise ValueError('manual STOP retained: '+repr(stopped()))
        child=run/'evaluation';ledger=common.read_json(child/'budget_ledger.json')
        queries=common.read_json(child/'teacher_query_ledger.json')
        if queries['attempted_calls']>=cfg['max_teacher_calls'] or queries['cap_calls']!=cfg['max_teacher_calls']:
            raise ValueError('original teacher work budget exhausted or changed')
        if policy.GRANT.exists():
            grant=policy.load_grant()
        else:
            proof=common.read_json(policy.PROOF)
            if proof['status']!='PASS' or proof['adapter_sources']!=policy.sources() or proof['original_runtime_sources']!=cfg['sources']:
                raise ValueError('advisory-time acceptance missing')
            folder=policy.GRANT.parent/'time_policy_001'
            folder.mkdir(parents=True,exist_ok=True)
            for name in ('budget_ledger.json','heartbeat.json','BUDGET_EXHAUSTED.json'):
                path=child/name
                if path.exists():
                    archived=folder/name
                    if archived.exists():
                        raise ValueError('addendum original evidence already exists without grant')
                    archived.write_bytes(path.read_bytes())
            grant={'schema':'n26-advisory-time-addendum-v1','run':str(run),'original_contract_digest':cfg['digest'],
                'policy':'elapsed_time_advisory','direct_user_authorization':USER_REQUEST,
                'authorization_source':'direct user reply in this chat, 2026-10-12; replaces time caps as stop conditions',
                'teacher_calls_cap':cfg['max_teacher_calls'],'episodes':cfg['episodes'],'continuation_steps':cfg['continuation_steps'],
                'original_nominal_cap_seconds':ledger['cap_seconds'],'spent_seconds_preserved':ledger['spent_seconds'],
                'attempted_calls_preserved':queries['attempted_calls'],'adapter_sources':policy.sources(),
                'verification_file':str(policy.PROOF),'verification_sha256':common.sha256_file(policy.PROOF),'created_utc':common.now_utc()}
            common.write_json(policy.GRANT,grant)
        # Archive only a time-triggered refusal, never a scientific query cap.
        marker=child/'BUDGET_EXHAUSTED.json'
        if marker.exists():
            record=common.read_json(marker)
            if record.get('reason')=='frozen teacher query cap reached' or 'spent_seconds' not in record:
                raise ValueError('scientific budget refusal retained')
            history=policy.GRANT.parent/'time_policy_001'
            common.atomic_replace(marker,history/f'time-marker-consumed-{time.time_ns()}.json')
        # A safe budget pause receipt may remain without a user STOP.
        if (child/'PAUSE_REQUEST.json').exists():
            cycle_control.resume(child,note=note)
        original.shared.write_state=lambda r,s:common.write_json(Path(r)/'PIPELINE_STATE.json',s)
        shared.start(cfg,run,'resume',note)
        state=common.read_json(run/'PIPELINE_STATE.json')
        state['time_policy_addendum']={'file':str(policy.GRANT),'sha256':common.sha256_file(policy.GRANT),'policy':'elapsed_time_advisory'}
        common.write_json(run/'PIPELINE_STATE.json',state)
        log=run/'logs'/f'advisory-resume-{time.time_ns()}.log'
        p=spawn_detached([sys.executable,'-u','-B','-m','research.banked_rotation_extension.control','run','--user-note',note],config.ROOT,log)
        import psutil
        token={'pid':p.pid,'created':psutil.Process(p.pid).create_time(),'log':str(log),'time_policy_addendum_sha256':common.sha256_file(policy.GRANT)}
        common.write_json(run/'DISPATCH.json',token)
        print(token)


def wait_resource(run):
    began=time.monotonic()
    while lab_busy():
        progress(run,'WAITING_RESOURCE',reason='verified exclusive native-lab owner; elapsed time is advisory',resource_wait_seconds=time.monotonic()-began)
        if stopped():
            raise Paused('manual STOP before resource admission')
        time.sleep(2)
    common.write_json(Path(run)/'RESOURCE_WAIT.json',{'seconds':time.monotonic()-began,'status':'ADMITTED','updated_utc':common.now_utc()})


def worker(note):
    policy.load_grant()
    runner.Budget=policy.AdvisoryTimeBudget
    original.wait_for_lab=wait_resource
    evaluate=runner.evaluate
    def with_addendum(cfg,path):
        result=evaluate(cfg,path)
        result.update(time_policy_addendum_sha256=common.sha256_file(policy.GRANT),elapsed_time_is_advisory=True,
            original_nominal_time_cap_seconds=1200,scientific_work_units_unchanged=True)
        common.write_json(Path(path)/'RESULT.json',result)
        return result
    runner.evaluate=with_addendum
    original.worker(config.load(),config.RUN,note)


def snapshot():
    from research.p1_closeout import monitor
    state=shared.status(config.RUN)
    text=base_snapshot(config.RUN).replace('P1 research and paper closeout','N26 original run — advisory elapsed time')
    if state['status'] in ('RUNNING','READY','WAITING_RESOURCE') and not any(state[k] for k in ('owner_alive','dispatch_alive','launcher_alive')):
        text+='\nObserved: WORKER_EXITED — technical review needed; persisted state is stale.'
    token=common.read_json(config.RUN/'DISPATCH.json')
    text+=f"\nWorker PID: {token['pid']} | creation: {token['created']} | alive: {state['dispatch_alive']}"
    text+='\nTime: accumulated diagnostic only; nominal1200s is no longer a stop condition.\nHard work bounds:8 episodes,288 teacher attempts,400 continuation actions/cell.\nManual STOP remains effective. Log: '+token['log']
    return text


def main():
    p=argparse.ArgumentParser()
    p.add_argument('command',choices=['resume','run','status','monitor'])
    p.add_argument('--user-note');p.add_argument('--once',action='store_true')
    args=p.parse_args()
    if args.command=='resume':
        authorize_and_resume(args.user_note)
    elif args.command=='run':
        worker(args.user_note)
    elif args.command=='status':
        print(shared.status(config.RUN));print(snapshot())
    else:
        from research.p1_closeout import monitor
        monitor.snapshot=lambda run:snapshot()
        return monitor.main(['--run',str(config.RUN)]+(['--once'] if args.once else []))


if __name__=='__main__':
    main()
