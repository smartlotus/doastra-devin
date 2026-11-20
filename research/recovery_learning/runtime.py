"""N33 cumulative hard budget, using existing ownership and resource admission."""
import time
from research.p1_closeout.runtime import Budget as BaseBudget,Paused,progress
from research.angular_supervision.runtime import wait_resource
from research.skill_recovery import common

class Budget(BaseBudget):
    def account(self):
        now=time.perf_counter()
        self.state['spent_seconds']+=now-self.last
        self.last=now
        self.state.update(hard_time_cap=True,time_limit_policy='cumulative_hard_caps')
        common.write_json(self.path,self.state)
