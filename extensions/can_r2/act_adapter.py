"""Can ACT interface preparation; this module does not admit data or launch training."""
from dataclasses import dataclass
import numpy as np

CAMERAS=('agentview','robot0_eye_in_hand')
JOINT_NAMES=tuple('robot0_joint'+str(i) for i in range(1,8))+(
    'gripper0_right_finger_joint1','gripper0_right_finger_joint2')
IMAGE_MEAN=np.asarray([.485,.456,.406],dtype=np.float32)
IMAGE_STD=np.asarray([.229,.224,.225],dtype=np.float32)


@dataclass(frozen=True)
class CanACTSpec:
    """Existing manipulation_lab ACT defaults, with Can feature dimensions.

    These are engineering interface defaults, not a frozen45/180 recipe.
    """
    image_size:int=84
    chunk_size:int=16
    action_steps:int=4
    dim_model:int=128
    encoder_layers:int=2
    pretrained_backbone_weights:str|None=None
    device:str='cuda'

    def __post_init__(self):
        if self.image_size!=84:raise ValueError('Current qualified camera candidate is84x84')
        if any(type(n) is not int or n<1 for n in (self.chunk_size,self.action_steps,self.dim_model,self.encoder_layers)):
            raise ValueError('Positive ACT architecture dimensions required')
        if self.action_steps>self.chunk_size or self.dim_model%4:raise ValueError('ACT chunk/head dimensions differ')
        if self.chunk_size>100 or self.dim_model not in (64,128,256,512) or self.encoder_layers>4:
            raise ValueError('Architecture outside the existing ACT profile')
        if self.pretrained_backbone_weights is not None:raise ValueError('This interface inherits the existing random backbone default; a different initialization needs its own recipe')
        if self.device!='cuda':raise ValueError('Actual policy construction belongs to the cloud CUDA training job')


def constructor_fields(spec=CanACTSpec()):
    """Return plain configuration data without importing Torch or LeRobot."""
    return dict(input_features={
      'observation.state':dict(type='STATE',shape=(9,)),
      **{'observation.images.'+name:dict(type='VISUAL',shape=(3,spec.image_size,spec.image_size)) for name in CAMERAS}},
      output_features={'action':dict(type='ACTION',shape=(7,))},
      device=spec.device,chunk_size=spec.chunk_size,n_action_steps=spec.action_steps,
      dim_model=spec.dim_model,n_heads=4,dim_feedforward=spec.dim_model*4,
      n_encoder_layers=spec.encoder_layers,n_decoder_layers=1,latent_dim=16,n_vae_encoder_layers=1,
      pretrained_backbone_weights=spec.pretrained_backbone_weights,dropout=0.,kl_weight=10.,push_to_hub=False)


def make_config(spec=CanACTSpec()):
    """Use the installed LeRobot ACTConfig at the actual cloud execution boundary.

    No model is constructed here. Calling code still owns data qualification,
    fixed sources/initialization and the registered training contract.
    """
    from lerobot.configs.types import FeatureType,PolicyFeature
    from lerobot.policies.act.configuration_act import ACTConfig
    fields=constructor_fields(spec)
    for name in ('input_features','output_features'):
        fields[name]={key:PolicyFeature(type=FeatureType[row['type']],shape=row['shape']) for key,row in fields[name].items()}
    return ACTConfig(**fields)


def _floats(value,shape,name):
    array=np.asarray(value)
    if array.shape!=shape or array.dtype.kind!='f' or not np.isfinite(array).all():
        raise ValueError(name+' numeric shape/type/finite mismatch')
    with np.errstate(over='ignore',invalid='ignore'):result=np.asarray(array,dtype=np.float32)
    if not np.isfinite(result).all():raise ValueError(name+' is not finite in training precision')
    return result


def _stats(stats,fit_ids):
    if not fit_ids or any(type(x) is not str or not x for x in fit_ids) or len(set(fit_ids))!=len(fit_ids) or stats.get('fit_ids')!=list(fit_ids):
        raise ValueError('Declared statistics fit IDs differ from the calling contract')
    result={}
    for key,width in (('observation.state',9),('action',7)):
        row=stats[key]
        mean=_floats(row['mean'],(width,),key+'mean');std=_floats(row['std'],(width,),key+'std')
        if np.any(std<=0):raise ValueError('Nonpositive training standard deviation')
        result[key]=(mean,std)
    return result


def format_observation(state,images,stats,*,fit_ids,joint_names,spec=CanACTSpec()):
    """Shared train/serve observation path; serving never needs action targets.

    Inputs must already have a verified source/frame/joint/action mapping. This
    numerical interface alone cannot establish those scientific qualifications.
    It never slices the raw71D simulator state or flips/crops camera images.
    """
    if tuple(joint_names)!=JOINT_NAMES:raise ValueError('Named proprioceptive joint order differs')
    state=np.asarray(state)
    if state.ndim!=2 or state.shape[1]!=9 or state.shape[0]<1:raise ValueError('Expected named9D proprioception, not raw simulator state')
    n=state.shape[0];state=_floats(state,(n,9),'state')
    if set(images)!=set(CAMERAS):raise ValueError('Both exact Can camera names are required')
    norm=_stats(stats,fit_ids)
    result={'observation.state':np.array((state-norm['observation.state'][0])/norm['observation.state'][1],dtype=np.float32,copy=True)}
    for name in CAMERAS:
        frame=np.asarray(images[name])
        if frame.dtype!=np.uint8 or frame.shape!=(n,spec.image_size,spec.image_size,3):
            raise ValueError(name+' must contain the actual HWC uint8 frames')
        chw=frame.transpose(0,3,1,2).astype(np.float32)/np.float32(255.)
        result['observation.images.'+name]=np.ascontiguousarray((chw-IMAGE_MEAN[None,:,None,None])/IMAGE_STD[None,:,None,None])
    if any(not np.isfinite(x).all() for x in result.values()):
        raise ValueError('Normalized input is not finite')
    return result


def format_batch(state,action_chunks,images,action_is_pad,stats,*,fit_ids,joint_names,spec=CanACTSpec()):
    result=format_observation(state,images,stats,fit_ids=fit_ids,joint_names=joint_names,spec=spec)
    n=result['observation.state'].shape[0];raw=np.asarray(action_chunks)
    # Check the source values before float32 conversion could round an
    # out-of-domain label back onto a boundary.
    if raw.dtype.kind=='f' and np.any(np.abs(raw)>1):raise ValueError('Raw normalized controller action exceeds[-1,1]')
    action=_floats(raw,(n,spec.chunk_size,7),'action')
    padding=np.asarray(action_is_pad)
    if padding.dtype!=np.bool_ or padding.shape!=(n,spec.chunk_size):raise ValueError('Action padding mask differs')
    if np.any(np.all(padding,axis=1)):raise ValueError('A sample cannot contain only padded targets')
    mean,std=_stats(stats,fit_ids)['action'];normalized=np.array((action-mean)/std,dtype=np.float32,copy=True)
    if not np.isfinite(normalized).all():raise ValueError('Normalized action is not finite')
    result.update(action=normalized,action_is_pad=padding.copy())
    return result


def decode_action(normalized,stats,*,fit_ids):
    """Inverse of external action normalization; clipping is not hidden here."""
    values=np.asarray(normalized)
    if values.ndim<1 or values.shape[-1]!=7:raise ValueError('ACT output must retain7D actions')
    values=_floats(values,values.shape,'normalized output');mean,std=_stats(stats,fit_ids)['action']
    result=values*std+mean
    if not np.isfinite(result).all():raise ValueError('Decoded action not finite')
    return result


def as_torch_batch(formatted,device='cuda'):
    """Only invoked inside the admitted training job, after format_batch."""
    import torch
    if device!='cuda':raise ValueError('No local CPU model execution in this adapter')
    return {key:torch.as_tensor(value,device=device) for key,value in formatted.items()}
