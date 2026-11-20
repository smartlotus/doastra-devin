import numpy as np

def subtree(parent,root):
    result=set()
    for body in range(len(parent)):
        current=body
        while current:
            if current==root:result.add(body);break
            current=int(parent[current])
    return result

def robot_root(parent,ee,block):
    root=int(ee)
    while int(parent[root])!=0:
        candidate=int(parent[root])
        if block in subtree(parent,candidate):break
        root=candidate
    ids=subtree(parent,root)
    if ee not in ids or block in ids or len(ids)<2:raise ValueError('cannot identify disjoint robot kinematic subtree')
    return root,ids

def world_wrench(frame,local,block_is_geom2,position,com):
    frame=np.asarray(frame,dtype=np.float64).reshape(3,3);local=np.asarray(local,dtype=np.float64)
    sign=1. if block_is_geom2 else -1.
    force=sign*(frame.T@local[:3]);torque=sign*(frame.T@local[3:])
    moment=torque+np.cross(np.asarray(position)-np.asarray(com),force)
    return force,moment

def gravity_check():
    import mujoco
    xml='<mujoco><option timestep="0.002"/><worldbody><geom name="floor" type="plane" size="1 1 .1"/><body name="ball" pos="0 0 .08"><freejoint/><geom name="ballgeom" type="sphere" size=".05" mass="1"/></body></worldbody></mujoco>'
    model=mujoco.MjModel.from_xml_string(xml);data=mujoco.MjData(model)
    for _ in range(1000):mujoco.mj_step(model,data)
    ball=model.body('ball').id;total=np.zeros(3);pairs=0
    for index in range(data.ncon):
        c=data.contact[index];b1=int(model.geom_bodyid[c.geom1]);b2=int(model.geom_bodyid[c.geom2])
        if ball not in (b1,b2):continue
        local=np.zeros(6);mujoco.mj_contactForce(model,data,index,local)
        force,_=world_wrench(c.frame,local,b2==ball,c.pos,data.xipos[ball]);total+=force;pairs+=1
    if not pairs or total[2]<=0 or abs(total[2]-9.81)>.5:raise ValueError('contact force direction/gravity support check failed')
    return {'status':'PASS','mujoco_version':mujoco.__version__,'support_force_world_N':total.tolist(),'expected_weight_N':9.81,
        'convention':'contact frame rows are world axes; force acts geom1 to geom2; block force is positive for geom2, negated for geom1'}
