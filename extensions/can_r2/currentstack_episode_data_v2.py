"""Single fixed action tape and N+1/N episode ledger. No simulator imports."""
from pathlib import Path
import hashlib,json
import numpy as np
CAMERAS=('agentview','robot0_eye_in_hand')
JOINTS=tuple('robot0_joint'+str(i) for i in range(1,8))+('gripper0_right_finger_joint1','gripper0_right_finger_joint2')
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def array_sha(value):return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
def load_tape(base,c):
    base=Path(base);ref=c['episode_input'];p=base/'inputs/demo_1/raw_action.npy'
    if sha(p)!=ref['action_file_sha256']:raise ValueError('Exact original action file required')
    a=np.load(p,allow_pickle=False)
    if a.shape!=(118,7) or a.dtype.str!='<f8' or not np.isfinite(a).all() or np.abs(a).max()>1 or array_sha(a)!=ref['action_array_sha256']:raise ValueError('Fixed finite unmodified118x7 action tape required')
    s=np.load(base/'inputs/demo_1/raw_state_audit_only.npy',allow_pickle=False)
    if s.shape!=(118,71) or s.dtype.str!='<f8' or array_sha(s[0])!=ref['initial_state0_bytes_sha256'] or s[0,0]!=0:raise ValueError('Exact audit-only initial state0 required')
    if ref['episode']!='demo_1' or ref['partition']!='official_train' or ref['new_independent_sources']!=0:raise ValueError('Train-source lineage differs')
    return a

class EpisodeWriter:
    def __init__(self,store,output,tape,contract):
        self.store=store;self.output=Path(output);self.folder=self.output/'episode';self.folder.mkdir(exist_ok=False)
        self.tape=np.array(tape,copy=True);self.c=contract;self.actions=[];self.observations=[];self.pending=None;self.image_paths=set();self.cloud_through=-1
        if self.tape.shape!=(118,7) or self.tape.dtype!=np.float64 or not np.isfinite(self.tape).all() or np.max(np.abs(self.tape))>1:raise ValueError('Exactly118 original7D actions required')
        if array_sha(self.tape)!=contract['episode_input']['action_array_sha256']:raise ValueError('Writer tape identity differs')
        self.store.write(self.folder/'STARTED.json',dict(status='NEW_CURRENTSTACK_EXECUTION',source=contract['episode_input'],source_replay_not_historical_state_conversion=True,independent_new_sources=0,training_updates=0,expected_observations=119,expected_actions=118,resume_or_native_replay_authorized=False))
    def observation(self,index,state,images,physics_time,task_geometry):
        if type(index) is not int or index!=len(self.observations):raise ValueError('Monotonic observation index required')
        a=np.asarray(state)
        if a.shape!=(9,) or a.dtype!=np.float64 or not np.isfinite(a).all():raise ValueError('Only current named9D float64 proprioception allowed')
        n=25*index+2;u=np.finfo(float).eps/2;clock_bound=(n*u/(1-n*u))*max(1.,abs(index*.05))
        if not np.isfinite(physics_time) or abs(physics_time-index*.05)>clock_bound:raise ValueError('Observation20Hz cumulative roundoff bound differs')
        if set(images)!=set(CAMERAS):raise ValueError('Both original cameras required')
        for camera,image in images.items():
            if image['path']!='frames/observation_'+str(index).zfill(3)+'_'+camera+'.npy':raise ValueError('Only this current-env data frame index is allowed; no warmup substitution')
            rel=Path(image['path']);p=(self.output/rel).resolve();p.relative_to(self.output.resolve())
            if rel.as_posix() in self.image_paths:raise ValueError('No warmup/repeated-frame reference may replace a data observation')
            pixels=np.load(p,allow_pickle=False)
            if pixels.shape!=(84,84,3) or pixels.dtype!=np.uint8 or np.ptp(pixels)==0 or sha(p)!=image['sha256'] or array_sha(pixels)!=image['pixel_sha256']:raise ValueError('Actual RGB frame proof differs')
        if predicate_from_saved_geometry(task_geometry)!=task_geometry['original_success']:raise ValueError('Original task predicate and independent geometry disagree')
        state_path=self.folder/('state_'+str(index).zfill(3)+'.npy')
        with self.store.atomic(state_path,1024) as f:np.save(f,a,allow_pickle=False)
        record=dict(index=index,physics_time=float(physics_time),clock_roundoff_bound=clock_bound,joint_names=list(JOINTS),state_path=state_path.relative_to(self.output).as_posix(),state_sha256=sha(state_path),images=images,features='Current named9D qpos; raw71D excluded',source='CURRENT_CONTROLLED_ENV',image_row_order='OPENGL_RAW_UNFLIPPED',task_geometry_audit_only=task_geometry)
        p=self.folder/('OBS_'+str(index).zfill(3)+'.json');self.store.write(p,record)
        self.observations.append(record);self.image_paths.update(v['path'] for v in images.values())
        return [state_path.relative_to(self.output).as_posix(),p.relative_to(self.output).as_posix()]
    def begin(self,index,action,physics_time):
        a=np.asarray(action)
        if self.pending is not None or index!=len(self.actions) or len(self.observations)!=index+1 or index>=118:raise ValueError('Action/observation prefix is not a fresh safe boundary')
        if a.shape!=(7,) or a.dtype!=np.float64 or a.tobytes()!=self.tape[index].tobytes():raise ValueError('Original action bytes must not be clipped or altered')
        if physics_time!=self.observations[-1]['physics_time']:raise ValueError('Action timestamp not bound to preceding observation')
        self.pending=dict(index=index,action=a.tolist(),action_raw_sha256=array_sha(a),before_time=float(physics_time),state='OPENED_NO_NATIVE_REPLAY')
        p=self.folder/('OPENED_'+str(index).zfill(3)+'.json');self.store.write(p,self.pending)
        return p.relative_to(self.output).as_posix()
    def complete(self,index,action,after_time,native_delta,returned_done):
        if self.pending is None or self.pending['index']!=index or len(self.observations)!=index+2:raise ValueError('Opened action and new observation required')
        if np.asarray(action).tobytes()!=self.tape[index].tobytes() or native_delta['physics']!=25 or native_delta['split_step']!=0:raise ValueError('Applied action/native step proof differs')
        dt=after_time-self.pending['before_time'];bound=64*np.finfo(float).eps*max(1.,abs(after_time)+abs(self.pending['before_time']))
        if abs(dt-.05)>bound or after_time!=self.observations[-1]['physics_time'] or returned_done:raise ValueError('Action clock/done boundary differs')
        record=dict(self.pending,state='LOCAL_COMPLETE_UNSYNCED',after_time=float(after_time),dt=float(dt),native_delta=native_delta,next_observation=index+1)
        p=self.folder/('ACTION_'+str(index).zfill(3)+'.json');self.store.write(p,record);self.actions.append(record);self.pending=None
        return p.relative_to(self.output).as_posix()
    def cloud_confirmed(self,index):
        if index!=len(self.actions)-1 or self.pending is not None:raise ValueError('Only complete safe prefix can become cloud confirmed')
        self.cloud_through=index
        p=self.folder/('CLOUD_'+str(index+1).zfill(3)+'.json');self.store.write(p,dict(actions=index+1,observations=len(self.observations),native_replay_allowed=False))
    def finish(self,original_success):
        if type(original_success) is not bool or self.pending is not None or len(self.actions)!=118 or len(self.observations)!=119 or len(self.image_paths)!=238:raise ValueError('Complete118action/119obs/238uniqueRGB required')
        if self.observations[-1]['task_geometry_audit_only']['original_success']!=original_success:raise ValueError('Final original predicate differs from final observed geometry')
        a=np.asarray([v['action'] for v in self.actions],dtype=np.float64)
        if a.tobytes()!=self.tape.tobytes():raise ValueError('Full applied action tape changed')
        files=[]
        for name,value in (('applied_actions.npy',a),('proprioception.npy',np.stack([np.load(self.output/v['state_path'],allow_pickle=False) for v in self.observations]))):
            p=self.folder/name
            with self.store.atomic(p,value.nbytes+1024) as f:np.save(f,value,allow_pickle=False)
            files.append(p.relative_to(self.output).as_posix())
        value=dict(status='ENGINEERING_EPISODE_LOCAL_COMPLETE_UNSYNCED' if original_success else 'COMPLETE_ACTION_TAPE_ORIGINAL_TASK_FAILURE',observations=119,actions=118,dataset_RGB=238,physical_steps=2950,original_success_predicate=original_success,train_admission='PENDING_FULL_PERSISTENCE_RELEASE_AND_OWNER_AUDIT' if original_success else 'REJECTED_TASK_FAILURE',new_independent_sources=0,historical_state_equivalence='UNQUALIFIED',full_C1='UNQUALIFIED',student='NOT_MEASURED',action_array_sha256=array_sha(a),source=self.c['episode_input'])
        p=self.folder/'FINAL_EPISODE.json';self.store.write(p,value);files.append(p.relative_to(self.output).as_posix())
        return value,files
    def close_prefix(self,error_type):
        p=self.folder/'CLOSED_PREFIX.json'
        if not p.exists():self.store.write(p,dict(status='FAILED_OR_UNKNOWN_PREFIX_NOT_ADMITTED',error_type=error_type,completed_actions=len(self.actions),observations=len(self.observations),cloud_through=self.cloud_through,opened_action=self.pending,expected_actions=118,expected_observations=119,native_replay_allowed=False,training_admission=False))


def predicate_from_saved_geometry(record):
    """Exact source expression from pinned PickPlace; audit arrays never policy input."""
    names=record['object_names'];positions=np.asarray(record['object_positions'],dtype=np.float64);eef=np.asarray(record['eef_site_positions'],dtype=np.float64)
    bin2=np.asarray(record['bin2_pos'],dtype=np.float64);size=np.asarray(record['bin_size'],dtype=np.float64)
    if len(names)!=4 or len(set(names))!=4 or positions.shape!=(4,3) or eef.shape!=(1,3) or bin2.shape!=(3,) or size.shape!=(3,) or not all(np.isfinite(x).all() for x in (positions,eef,bin2,size)) or np.any(size<=0):raise ValueError('Complete finite original task geometry required')
    if record['single_object_mode']!=2 or names[record['object_id']]!='Can' or record['active_object']!='Can':raise ValueError('Original fixed Can task mode differs')
    flags=[]
    for i,pos in enumerate(positions):
        lowx=bin2[0]-(size[0]/2 if i in (0,2) else 0);lowy=bin2[1]-(size[1]/2 if i<2 else 0)
        inside=lowx<pos[0]<lowx+size[0]/2 and lowy<pos[1]<lowy+size[1]/2 and bin2[2]<pos[2]<bin2[2]+.1
        dist=min(np.linalg.norm(v-pos) for v in eef);reach=1-np.tanh(10.*dist)
        flags.append(int(inside and reach<.6))
    if flags!=record['objects_in_bins']:raise ValueError('Original per-object success flags differ')
    return bool(np.sum(flags)>0)
