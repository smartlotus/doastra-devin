"""Standalone raw first-input/cut/command/physical verification for three branches."""
from pathlib import Path
import json,hashlib
import numpy as np


def digest(arrays):
    h=hashlib.sha256()
    for name,value in sorted(arrays.items()):
        h.update(name.encode());h.update(str(value.dtype).encode());h.update(repr(value.shape).encode());h.update(np.ascontiguousarray(value).tobytes())
    return h.hexdigest()


def main():
    folder=Path(__file__).resolve().parent
    record=json.loads((folder/'development_shared_cut.json').read_text())
    rows={r['arm']:r for r in record['outcomes']};out={};cut=150
    if set(rows)!={'base','one','persistent'}:raise ValueError('branch membership')
    with np.load(folder/'development_shared_cut_traces.npz',allow_pickle=False) as f:
        first_input=digest({k:f['bank_'+k] for k in ('cam_top','cam_side','joint_state')})
        if first_input!=record['common_first_input_sha256']:raise ValueError('bank pixel/joint checksum')
        first_predictor=None
        for arm,row in rows.items():
            fields={k[len(arm+'_cut_'):]:f[k] for k in f.files if k.startswith(arm+'_cut_')}
            if digest(fields)!=record['common_cut_physical_sha256']:raise ValueError('common full cut')
            if first_predictor is None:first_predictor=f[arm+'_first_base']
            elif not np.array_equal(first_predictor,f[arm+'_first_base']):raise ValueError('first predictor not shared')
            d=np.linalg.norm(f[arm+'_block']-f[arm+'_target'],axis=1);yaw=f[arm+'_yaw'];hits=np.flatnonzero((d<=.015)&(yaw<=5))
            if bool(len(hits))!=row['success'] or (len(hits) and hits[0]!=cut+row['continuation_steps']):raise ValueError('physical first task success')
            steps=len(f[arm+'_actions'])-cut
            if steps!=row['continuation_steps']:raise ValueError('continuation count')
            if not np.array_equal(f[arm+'_actions'][cut:cut+min(6,steps)],f[arm+'_first_out'][:min(6,steps)]):raise ValueError('first targets not executed')
            out[arm]={'success':bool(len(hits)),'continuation_steps':steps,'final_dxy_mm':float(d[-1]*1000),'final_yaw_deg':float(yaw[-1]),
                      'three_control_dxy_mm':float(d[cut+3]*1000),'three_control_yaw_deg':float(yaw[cut+3])}
        delta=np.linalg.norm(f['one_first_out']-f['base_first_out'],axis=1)*1000
        same=bool(np.array_equal(f['one_block'],f['persistent_block']) and np.array_equal(f['one_yaw'],f['persistent_yaw']))
    result={'outcomes':out,'common_first_input_sha256':first_input,'first_correction_lane_l2_mm':delta.tolist(),
            'one_persistent_entire_block_yaw_identical':same,
            'scope':'three selected common-bank raw outcomes;no base controls invented after success,no model/encoder reconstruction or population inference'}
    (folder/'reproduced_shared_cut.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print('Shared-cut bank pixels/full physics/first commands and3 raw outcomes reproduced.')
    return result


if __name__=='__main__':main()
