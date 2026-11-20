"""Independent float64 analytic oracle for the declared legacy hybrid fields."""
import numpy as np
U32=float(np.finfo(np.float32).eps/2)
GAMMA64=64*U32/(1-64*U32)
ROTATION_BOUND=8*GAMMA64
INPUT_UNIT_BOUND=256*float(np.finfo(np.float64).eps)

def rotation_xyzw(q,input_unit=False):
    q=np.asarray(q,dtype=np.float64)
    if q.shape!=(4,) or not np.all(np.isfinite(q)):raise ValueError('Finite4D quaternion required')
    bound=INPUT_UNIT_BOUND if input_unit else ROTATION_BOUND
    if abs(float(np.dot(q,q))-1)>bound:raise ValueError('Quaternion unit constraint failed')
    x,y,z,w=q
    return np.array([[w*w+x*x-y*y-z*z,2*(x*y-w*z),2*(x*z+w*y)],
                     [2*(x*y+w*z),w*w-x*x+y*y-z*z,2*(y*z-w*x)],
                     [2*(x*z-w*y),2*(y*z+w*x),w*w-x*x-y*y+z*z]])

def evaluate(name,value,s):
    shapes={'joint_pos':(7,),'joint_vel':(7,),'gripper_pos':(2,),'gripper_vel':(2,),'eef_site_pos':(3,),'eef_body_wxyz':(4,),'eef_site_matrix':(3,3),'Can_pos':(3,),'Can_wxyz':(4,)}
    if set(s)!=set(shapes):raise ValueError('Exact registered reference fields required')
    checked={}
    for key,shape in shapes.items():
        array=np.asarray(s[key],dtype=np.float64)
        if array.shape!=shape or not np.all(np.isfinite(array)):raise ValueError('Reference shape/finite constraint failed: '+key)
        checked[key]=array
    s=checked
    actual=np.asarray(value,dtype=np.float64)
    if not np.all(np.isfinite(actual)):raise ValueError('Nonfinite observation')
    p=np.asarray(s['eef_site_pos'],dtype=np.float64);obj=np.asarray(s['Can_pos'],dtype=np.float64)
    qb=np.asarray(s['eef_body_wxyz'],dtype=np.float64)[[1,2,3,0]]
    qo=np.asarray(s['Can_wxyz'],dtype=np.float64)[[1,2,3,0]]
    rb=rotation_xyzw(qb,True);ro=rotation_xyzw(qo,True)
    absolute={'robot0_joint_pos':s['joint_pos'],'robot0_joint_vel':s['joint_vel'],
              'robot0_gripper_qpos':s['gripper_pos'],'robot0_gripper_qvel':s['gripper_vel'],
              'robot0_eef_pos':p,'Can_pos':obj,'robot0_joint_pos_cos':np.cos(s['joint_pos']),
              'robot0_joint_pos_sin':np.sin(s['joint_pos'])}
    if name in absolute:
        expected=np.asarray(absolute[name],dtype=np.float64)
        bound=64*np.finfo(np.float64).eps*max(1.,float(np.max(np.abs(expected))))
    elif name in ('robot0_eef_quat','robot0_eef_quat_site','Can_quat','Can_to_robot0_eef_quat'):
        actual=rotation_xyzw(actual)
        expected={'robot0_eef_quat':rb,'robot0_eef_quat_site':np.asarray(s['eef_site_matrix']).reshape(3,3),
                  'Can_quat':ro,'Can_to_robot0_eef_quat':rb.T@ro}[name]
        bound=ROTATION_BOUND
    elif name=='world_pose_in_gripper':
        expected=np.eye(4);expected[:3,:3]=rb.T;expected[:3,3]=-rb.T@p
        bound=ROTATION_BOUND*max(1.,float(np.linalg.norm(p,1)))
    elif name=='Can_to_robot0_eef_pos':
        expected=rb.T@(obj-p)
        bound=GAMMA64*max(1.,float(np.linalg.norm(p,1)+np.linalg.norm(obj,1)))
    else:raise ValueError('Unregistered active legacy sensor: '+name)
    if actual.shape!=expected.shape:raise ValueError('Observation shape differs')
    if not np.all(np.isfinite(expected)) or not np.isfinite(bound) or bound<0:raise ValueError('Oracle expected value/bound must be finite and nonnegative')
    error=float(np.max(np.abs(actual-expected)))
    if not np.isfinite(error) or error>bound:raise ValueError('Legacy formula oracle mismatch: '+name)
    return dict(name=name,max_abs_error=error,bound=float(bound),coordinate_definition='LEGACY_SITE_POSITION_BODY_ORIENTATION',sample_state='Arrays captured at actual callback, not inferred terminal state')
