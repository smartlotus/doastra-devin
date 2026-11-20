"""Frozen scientific decisions in pure Python; no model or native imports."""
from dataclasses import dataclass

ROOTS=(2036102010,2036102011)
CONDITIONS=(dict(id='home',kind='home',delta=[0.,0.]),
            dict(id='target_x_p030',kind='target',delta=[.03,0.]))


def registered_prefixes():
    return [dict(key=str(root)+'|'+condition['id'],root=root,condition=dict(condition))
            for root in ROOTS for condition in CONDITIONS]


@dataclass
class CutSelector:
    """Uses only past/current states; one cut per root, no replacement."""
    selected: bool=False
    consecutive_position_states: int=0
    ever_joint_hit: bool=False

    def observe(self,distance_m,yaw_deg):
        if distance_m<0 or yaw_deg<0 or yaw_deg>180:
            raise ValueError('Invalid saved task geometry')
        joint=distance_m<=.015 and yaw_deg<=5
        self.ever_joint_hit |= joint
        self.consecutive_position_states=self.consecutive_position_states+1 if distance_m<=.015 else 0
        choose=(not self.selected and not self.ever_joint_hit and
                self.consecutive_position_states>=7 and yaw_deg>5)
        if choose:self.selected=True
        return choose


def live_path_take(path_length,path_cursor,branch_controls,absolute_step):
    if path_length<1 or path_length>429 or not 0<=path_cursor<=path_length:
        raise ValueError('Unregistered primitive path/cursor')
    if not 0<=branch_controls<=120 or not 0<=absolute_step<=1000:
        raise ValueError('Live branch cursor outside cap')
    # Existing native-cut cadence: execute at most H6 selected lanes then recheck.
    # A completed path triggers a new sweep; a remaining path keeps its cursor.
    return min(6,path_length-path_cursor,120-branch_controls,1000-absolute_step)


def final_exit(prefix_count,cut_count,branches,technical_error=False):
    if technical_error:return 'INCOMPLETE_TECHNICAL_NO_REPLAY'
    if prefix_count!=4 or cut_count!=2 or len(branches)!=4:
        return 'SCOPE_NOT_OBSERVED_OR_INCOMPLETE'
    pairs={}
    for row in branches:
        if not row.get('valid',False):return 'INCOMPLETE_TECHNICAL_NO_REPLAY'
        if row['controller'] not in ('teacher','primitive'):raise ValueError('Unknown controller')
        group=pairs.setdefault(row['root'],{})
        if row['controller'] in group:raise ValueError('Duplicate branch')
        group[row['controller']]=row['success']
    if len(pairs)!=2 or any(set(group)!= {'teacher','primitive'} for group in pairs.values()):
        return 'SCOPE_NOT_OBSERVED_OR_INCOMPLETE'
    rescued=sum(group['primitive'] and not group['teacher'] for group in pairs.values())
    baseline_only=sum(group['teacher'] and not group['primitive'] for group in pairs.values())
    if all(group['primitive'] for group in pairs.values()) and rescued>=1 and baseline_only==0:
        return 'TWO_STATE_FIRST_HIT_WITNESS'
    return 'NOT_QUALIFIED_AT_THIS_SCOPE'
