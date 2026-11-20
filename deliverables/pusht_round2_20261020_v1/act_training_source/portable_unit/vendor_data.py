"""Exact pure input functions from short01 ACT data adapter."""
import numpy as np

def normalize(values,stat):
    return (values-np.asarray(stat['mean'],dtype=np.float32))/np.asarray(stat['std'],dtype=np.float32)

def unnormalize(values,stat):
    return values*np.asarray(stat['std'],dtype=np.float32)+np.asarray(stat['mean'],dtype=np.float32)

def action_window(actions,t,steps,chunk_size=16):
    if not 0<=t<steps or steps>len(actions):raise ValueError('Invalid executed-action anchor')
    indices=np.arange(t,t+chunk_size)
    return np.asarray(actions[np.minimum(indices,steps-1)],dtype=np.float32).copy(),indices>=steps

def observation_numpy(images,joints,stats):
    mean=np.asarray(stats['images']['mean'],dtype=np.float32)[:,None,None]
    std=np.asarray(stats['images']['std'],dtype=np.float32)[:,None,None]
    out={}
    for camera in ('cam_top','cam_side'):
        raw=np.asarray(images[camera])
        if raw.dtype!=np.uint8 or raw.shape!=(224,224,3):raise ValueError('Actual RGB224 observation differs')
        out['observation.images.'+camera]=(raw.astype(np.float32).transpose(2,0,1)/255.-mean)/std
    joints=np.asarray(joints,dtype=np.float32)
    if joints.shape!=(5,) or not np.isfinite(joints).all():raise ValueError('Actual5joint observation differs')
    out['observation.state']=normalize(joints,stats['state'])
    return out
