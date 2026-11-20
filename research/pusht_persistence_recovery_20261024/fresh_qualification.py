"""Bind the unchanged qualification report to two completed children on this VM."""
import json
from pathlib import Path


def read(path):return json.loads(Path(path).read_bytes())


def verify_fresh(base,qualification,endpoint,boot):
    base=Path(base).resolve();qualification=Path(qualification).resolve()
    if qualification!=base/'runs/qualification/QUALIFICATION.json':
        raise ValueError('This VM qualification directory required')
    config=read(base/'JOB_CONFIG.json')
    if config['endpoint']!=endpoint or endpoint=='gpu-t4-s-kkb-ass1a2-18ay2juj6bk3v':
        raise ValueError('Fresh actual endpoint required')
    if not boot or boot=='e9894a63-1f6f-44a6-9a32-0d8b90b9581d':
        raise ValueError('Fresh actual boot required')
    children=[]
    for mode in ('qualify-start','qualify-resume'):
        folder=base/'children'/('qualification_'+mode)
        intent=read(folder/'INTENT.json');owner=read(folder/'OWNER.json');ended=read(folder/'EXIT.json')
        argv=intent['argv']
        if (owner['boot_id']!=boot or ended['child']!=owner or ended['exit_code']!=0
                or ended['stdout_closed'] is not True or owner['pid']<=0 or owner['start_ticks']<=0
                or argv[argv.index('--run')+1]!=str(qualification.parent)
                or argv[argv.index('--mode')+1]!=mode):
            raise ValueError('Actual qualification child completion differs')
        children.append(owner)
    if children[0]==children[1]:raise ValueError('Two original processes required')
    return dict(endpoint=endpoint,boot_id=boot,children=children)
