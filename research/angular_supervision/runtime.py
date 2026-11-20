"""N27 advisory elapsed accounting, explicit STOP and verified resource waits."""
import time
from pathlib import Path
from research.skill_recovery import common
from research.p1_closeout.runtime import Budget as OriginalBudget, Paused, progress
from research.followup_suite.resources import lab_busy


class Budget(OriginalBudget):
    def __init__(self,run,nominal_hours):
        super().__init__(run,nominal_hours)
        self.state.update(hard_time_cap=False,time_limit_policy='advisory_only',
            authority='direct user instruction2026-10-12; frozen N27 elapsed_time_policy')

    def account(self):
        now=time.perf_counter()
        self.state['spent_seconds']+=now-self.last
        self.last=now
        common.write_json(self.path,self.state)

    def tick(self):
        self.account()
        scopes=[self.run,*[p for p in self.run.parents if p.is_relative_to(common.ROOT)]]
        if any((p/'STOP').exists() for p in scopes):
            common.write_json(self.run/'PAUSE_REQUEST.json',{'updated_utc':common.now_utc(),
                'spent_seconds':self.state['spent_seconds'],'boundary':'one conditioning/update or at most six executed actions','reason':'manual STOP'})
            raise Paused('pause requested')


def wait_resource(run):
    run=Path(run);began=time.monotonic()
    try:
        while lab_busy():
            progress(run,'WAITING_RESOURCE',resource_wait_seconds=time.monotonic()-began,
                reason='verified native-lab exclusive owner; elapsed estimate is advisory')
            if any((p/'STOP').exists() for p in (run,common.ROOT)):
                raise Paused('manual STOP before resource admission')
            time.sleep(2)
    finally:
        previous=common.read_json(run/'RESOURCE_WAIT.json') if (run/'RESOURCE_WAIT.json').exists() else {'seconds':0.}
        common.write_json(run/'RESOURCE_WAIT.json',{'seconds':previous['seconds']+time.monotonic()-began,'updated_utc':common.now_utc()})
