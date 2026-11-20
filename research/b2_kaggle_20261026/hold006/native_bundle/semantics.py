"""Training-only Oracle trigger semantics; no simulator/neural imports."""
import math
import re


class WorkspaceActionRejected(ValueError):pass
class IKActionRejected(ValueError):pass


def action_candidate(target,action,max_delta=.008):
    if len(target)!=3 or len(action)!=4 or not all(math.isfinite(float(v)) for v in [*target,*action]) or any(abs(float(v))>1 for v in action):
        raise ValueError('TECHNICAL_ERROR_INVALID_ACTION_CONTRACT')
    value=[float(t)+float(a)*max_delta for t,a in zip(target,action[:3])]
    if any(v<lo or v>hi for v,lo,hi in zip(value,[.13,-.12,.012],[.32,.13,.21])):
        raise WorkspaceActionRejected('Action leaves the development workspace')
    return value


def translate_step_error(error):
    message=str(error)
    if message=='Action leaves the development workspace':raise WorkspaceActionRejected(message) from error
    if re.fullmatch(r'Unreachable action target: IK residual [0-9]+\.[0-9]+ m',message):raise IKActionRejected(message) from error
    raise error


def decide(*,lifted,first_open_seen,action,object_xy,goal_xy,fixed_contact,moving_contact,accepted_student,teacher_queries,total_controls,target):
    action_candidate(target,action)
    first=bool(lifted and not first_open_seen and action[3]<=0)
    distance=math.hypot(object_xy[0]-goal_xy[0],object_xy[1]-goal_xy[1])
    if not math.isfinite(distance):raise ValueError('TECHNICAL_ERROR_NONFINITE_TRUTH')
    budget=accepted_student<80 and teacher_queries<160 and total_controls<240
    eligible=bool(first and distance>.018 and fixed_contact and moving_contact and budget)
    return {'first_postlift_open_candidate':first,'eligible_before_IK':eligible,'must_check_IK_before_switch':eligible,
            'next_first_open_seen':bool(first_open_seen or first),'truth_distance_m':distance,
            'execute_student_candidate':not eligible,'candidate_is_executed_label':False,'oracle_training_only':True}


def teacher_window(start,n,t,horizon=16):
    if type(start) is not int or not 0<=start<=t<n:raise ValueError('Illegalteacherstart')
    steps=[t+i for i in range(horizon)]
    return [min(i,n-1) for i in steps],[i>=n for i in steps]
