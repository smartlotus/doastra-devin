"""Separate task first-hit, stable-hold labels and resource censoring."""
from dataclasses import dataclass


@dataclass
class TaskHold:
    first_hit: int|None=None
    held_controls: int=0
    outcome: str='RUNNING'

    def observe(self,index,joint_hit,*,initial=False):
        if initial and joint_hit:
            self.outcome='INITIAL_SUCCESS_INVALID';return self.outcome
        if self.first_hit is None:
            if joint_hit:self.first_hit=index
            elif index>=1000:self.outcome='TASK_FAIL'
        elif index>self.first_hit:
            if not joint_hit:self.outcome='HOLD_FAIL';return self.outcome
            self.held_controls+=1
        if self.held_controls==10:self.outcome='FIRST_HIT_AND_HOLD_PASS'
        elif index>=1000 and self.first_hit is not None:self.outcome='HOLD_INCOMPLETE_AT_DEADLINE'
        return self.outcome


def screen_exit(rows):
    if len(rows)!=4:return 'INCOMPLETE'
    if any(row['outcome'] in ('RESOURCE_CENSORED','TECHNICAL_INCOMPLETE','INITIAL_SUCCESS_INVALID') for row in rows):return 'INCOMPLETE'
    return 'FOUR_UNIT_LABELER_SCOPE_SCREEN_PASS' if all(row['label_qualified'] for row in rows) else 'LABELER_SCOPE_NOT_QUALIFIED'


def replay_errors(reference,actual):
    """Tolerances have explicit fields and units, not one mixed-unit vector error."""
    import numpy as np
    tolerances=dict(qpos=1e-6,qvel=1e-6,mocap_pos=1e-6,ctrl=1e-6,
                    block_xy=1e-6,target_xy=1e-6,ee_xy=1e-6,dxy=1e-6,
                    yaw_error_deg=1e-6,time=1e-12)
    return {key:dict(max_error=float(np.max(np.abs(np.asarray(reference[key])-actual[key]),initial=0)),atol=limit,
                    passed=bool(np.allclose(reference[key],actual[key],atol=limit,rtol=0))) for key,limit in tolerances.items()}
