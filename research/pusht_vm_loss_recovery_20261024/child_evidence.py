"""Recheck actual recovery child records before releasing the current VM."""
import json
from pathlib import Path

ORDER=('qualification_qualify-start','qualification_qualify-resume',
       '96_7101_recover-vm-loss','24_7102_train','96_7102_train')


def audit(base,final):
    base=Path(base);folder=base/'children'
    names=sorted(p.name for p in folder.iterdir()) if folder.exists() else []
    if set(names)-set(ORDER):raise ValueError('Unexpected recovery child')
    actual=[name for name in ORDER if name in names]
    if actual!=list(ORDER[:len(actual)]):raise ValueError('Recovery child order has a gap')
    if final['status']=='FOUR_FORMAL_MODELS_PROVIDER_VERIFIED' and actual!=list(ORDER):
        raise ValueError('All five actual child exits required')
    rows=[]
    for name in actual:
        def read(file):return json.loads((folder/name/file).read_bytes())
        owner=read('OWNER.json');ended=read('EXIT.json');intent=read('INTENT.json');argv=intent['argv']
        if (owner['boot_id']!=final['remote_boot_id'] or ended['child']!=owner
                or ended['exit_code']!=0 or ended['stdout_closed'] is not True
                or type(owner['pid']) is not int or owner['pid']<=0
                or type(owner['start_ticks']) is not int or owner['start_ticks']<=0):
            raise ValueError('Exact current child closed exit missing')
        model,mode=name.rsplit('_',1)
        if Path(argv[argv.index('--run')+1]).name!=model:
            raise ValueError('Child run differs')
        if mode=='recover-vm-loss':
            if not any(str(v).endswith('/recovery_worker.py') for v in argv) or '--import-sha256' not in argv:
                raise ValueError('Actual recovery worker invocation required')
        elif argv[argv.index('--mode')+1]!=mode:
            raise ValueError('Child mode differs')
        rows.append(dict(name=name,owner=owner,exit_code=0))
    if len({(r['owner']['pid'],r['owner']['start_ticks']) for r in rows})!=len(rows):
        raise ValueError('Child identity reused')
    return rows
