"""Necessary CPU objective/exposure/gate checks; no Torch import or training."""
import ast
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from .prepare import prepare,ROOT,REPORT
from .objective import weights,reference_loss
from .arm import decision


def main():
    draft,actions,schedule=prepare()
    valid=selected=padding=first16=0
    raw_batches=[];pad_batches=[]
    mean=np.asarray(draft['intervention']['normalization_mean'])
    std=np.asarray(draft['intervention']['normalization_std'])
    for begin in range(0,4000,4):
        raws=[];pads=[]
        for row in schedule['uniform'][begin:begin+4]:
            a=actions[row['episode_id']];indices=row['start_frame']+np.arange(16)
            raws.append(a[np.minimum(indices,len(a)-1)]);pads.append(indices>=len(a))
            valid+=int((indices<len(a)).sum());padding+=int((indices>=len(a)).sum())
            first16+=int(((indices<len(a)) & (indices<16)).sum())
        raw=np.stack(raws);pad=np.stack(pads);w=weights(raw,pad)
        changed=w!=1
        expected=np.zeros(raw.shape,dtype=bool)
        expected[:,:,0]=(np.abs(raw[:,:,0])>.2) & ~pad
        assert np.array_equal(changed,expected)
        assert np.all(w[changed]==4) and np.all(w[~changed]==1)
        selected+=int(changed.sum())
        # Independent expression shows only selected dx adds 3x its old L1 term.
        target=(raw-mean)/std;pred=np.zeros_like(target)
        control=reference_loss(pred,target,raw,pad,.125,1.)
        candidate=reference_loss(pred,target,raw,pad,.125,4.)
        delta=3*(np.abs(target[:,:,0])*expected[:,:,0]).sum()/256
        assert np.isclose(candidate-control,delta,rtol=0,atol=1e-14)
    assert (valid,selected,padding,first16)==(58875,1003,5125,6286)
    # Strict +/-0.2 boundary and padded lateral labels never acquire weight.
    raw=np.zeros((4,16,4));pad=np.zeros((4,16),dtype=bool)
    raw[0,:6,0]=[-.2,.2,np.nextafter(.2,np.inf),np.nextafter(-.2,-np.inf),1,-1]
    pad[0,4:6]=True
    w=weights(raw,pad)
    assert np.array_equal(w[0,:6,0],[1,1,4,4,1,1])
    assert np.all(w[:,:,1:]==1)
    target=np.zeros_like(raw);pred=np.ones_like(raw)
    # Nonzero pad targets/predictions must not enter numerator, but remain in denominator.
    value=reference_loss(pred,target,raw,pad,2.,1.)
    assert value==20+(256-8)/256
    assert reference_loss(pred,target,raw,pad,3.,1.)-value==10.
    # Finite differences of the actual numeric objective isolate gradient support.
    raw[0,2,0]=.8;grad=np.zeros_like(raw);base=np.ones_like(raw)*.4;eps=1e-6
    for b,h,c in [(0,2,0),(0,1,0),(0,2,1),(0,4,0)]:
        plus=base.copy();minus=base.copy();plus[b,h,c]+=eps;minus[b,h,c]-=eps
        grad[b,h,c]=(reference_loss(plus,target,raw,pad,0.,4.)-
                     reference_loss(minus,target,raw,pad,0.,4.))/(2*eps)
    assert np.allclose([grad[0,2,0],grad[0,1,0],grad[0,2,1],grad[0,4,0]],
                       [4/256,1/256,1/256,0],rtol=0,atol=1e-9)
    # Gate boundaries: a lateral win must still fail any one of the five retention checks.
    anchors=schedule['anchors'];control=draft['control_reuse']['metrics']
    rows=[]
    for a in anchors:
        target=actions[a['episode_id']][a['frame']].tolist()
        rows.append({**a,'target':target,'prediction':target.copy()})
    assert decision(rows,anchors,draft)['decision']=='TRAINING_FIT_SIGNAL_ONLY'
    gate_checks=[]
    for channel,limit in enumerate(draft['gates']['retained_channel_limits']):
        bad=[{**r,'prediction':list(r['prediction'])} for r in rows]
        for r in bad:
            if r['group']=='retained':r['prediction'][channel]=r['target'][channel]+limit+.001
        d=decision(bad,anchors,draft)
        assert not d['retained_fit_gate'] and d['decision']=='STOP_EXACT_NEW_ARM'
        gate_checks.append('retained_channel_'+str(channel))
    bad=[{**r,'prediction':list(r['prediction'])} for r in rows]
    for r in bad:
        if r['group']=='retained' and r['frame']<16:
            r['prediction'][0]=r['target'][0]+draft['gates']['first16_retained_dx_mae_limit']+.001
    d=decision(bad,anchors,draft)
    assert not d['first16_retained_gate'] and d['retained_fit_gate']
    assert d['decision']=='STOP_EXACT_NEW_ARM'
    gate_checks.append('first16_only_failure_with_original_retention_pass')
    # Parse shipped code without creating bytecode or importing model/runtime.
    for path in Path(__file__).parent.glob('*.py'):ast.parse(path.read_text(encoding='utf-8'))
    result={'status':'PASS_CPU_NUMERIC_SCOPE_ONLY','python':sys.version.split()[0],'numpy':np.__version__,
            'uniform_windows':4000,'updates_not_executed':1000,'valid_target_slots':valid,
            'selected_dx_weight4_slots':selected,'padded_slots':padding,'first16_label_appearances':first16,
            'changed_other_channels':0,'schedule_regenerated':False,'mixed_branch_executed':False,
            'fixed_denominator':256,'strict_threshold_and_padding_check':'PASS',
            'objective_delta_identity_on_actual1000_batches':'PASS', 'kl_delta10':'PASS',
            'gradient_boundary_finite_difference':'PASS','gate_rejections':gate_checks,
            'runtime_metadata':draft['control_reuse']['runtime'],
            'first16_limit':draft['gates']['first16_retained_dx_mae_limit'],
            'not_verified':['Torch forward hook/autograd execution','model construction','optimizer updates',
                            'new runtime matching','new cloud persistence','production2400s fit','native or student behavior']}
    path=REPORT/'VERIFICATION.json'
    if path.exists():
        assert json.loads(path.read_bytes())==result
    else:path.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
