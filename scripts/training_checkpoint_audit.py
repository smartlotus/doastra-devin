"""Read-only audit of the latest saved training state. Does not resume a completed experiment."""
import argparse
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from spatial.core import inside,read_json,digest,file_hash,write_json
from spatial.student_train import verify_checkpoint
from spatial.runtime import code_fingerprint


def audit(run):
    import torch
    run=inside(ROOT,run);manifest=read_json(run/'manifest.json');pointer=read_json(run/'train_state.json')
    checkpoint=inside(run,Path(pointer['checkpoint']))
    if not checkpoint.is_relative_to(run/'checkpoints'):raise ValueError('checkpoint outside this training run')
    receipt=verify_checkpoint(checkpoint)
    if receipt['identity_hash']!=digest(manifest):raise ValueError('checkpoint is not bound to this training identity')
    state=torch.load(checkpoint/'training_state.pt',map_location='cpu',weights_only=False)
    if (state['identity_hash']!=receipt['identity_hash'] or state['step']!=receipt['step']
            or pointer['step']!=receipt['step']):raise ValueError('checkpoint/pointer/training-state disagreement')
    required=('optimizer','scheduler','rng','stream','elapsed','best')
    if any(name not in state for name in required):raise ValueError('incomplete restart state')
    if set(state['rng'])!={'python','numpy','torch','cuda'}:raise ValueError('incomplete random-number states')
    if not state['optimizer'].get('param_groups') or not state['scheduler'] or not state['stream']:
        raise ValueError('optimizer/scheduler/sampler state is empty')
    compatible=manifest['code']==code_fingerprint()
    probe=read_json(run/'resume_probe.json') if (run/'resume_probe.json').exists() else None
    return {'schema':'training-checkpoint-audit-v1','run':str(run),'checkpoint':str(checkpoint),
            'step':receipt['step'],'verdict':'CHECKPOINT_INTEGRITY_PASS','current_source_compatible':compatible,
            'restart_state_fields':list(required),'checkpoint_receipt_sha256':file_hash(checkpoint/'checkpoint.json'),
            'historical_equivalence_probe':probe,'probe_sha256':file_hash(run/'resume_probe.json') if probe else None,
            'execution_performed':False,'limits':'Complete state at the last committed checkpoint. Unsaved work may replay; no claim across changed software/hardware or physical power loss.'}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',required=True)
    parser.add_argument('--out');args=parser.parse_args();result=audit(args.run)
    if args.out:write_json(inside(ROOT,args.out),result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
