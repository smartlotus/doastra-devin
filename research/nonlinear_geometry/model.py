import numpy as np

def build():
    import torch
    return torch.nn.Sequential(torch.nn.Linear(266,128),torch.nn.LayerNorm(128),torch.nn.GELU(),torch.nn.Linear(128,128),torch.nn.LayerNorm(128),torch.nn.GELU(),torch.nn.Linear(128,9))

def metrics(y,pred,ids):
    rows=[]
    for sid in sorted(set(ids.tolist())):
        keep=ids==sid;e=pred[keep]-y[keep]
        rows.append({'reset_seed':int(sid),'contexts':int(keep.sum()),'block_goal_coordinate_rmse_mm':float(np.sqrt(np.mean(e[:,:2]**2))*1000),'ee_block_coordinate_rmse_mm':float(np.sqrt(np.mean(e[:,2:4]**2))*1000),'yaw_sincos_rmse':float(np.sqrt(np.mean(e[:,4:6]**2))),'block_observed_per_control_displacement_rmse_mm':float(np.sqrt(np.mean(e[:,6:8]**2))*1000),'yaw_observed_per_control_delta_rmse_deg':float(np.sqrt(np.mean(e[:,8]**2)))})
    return {'per_reset':rows,'macro':{k:float(np.mean([r[k] for r in rows])) for k in rows[0] if k not in ('reset_seed','contexts')}}
