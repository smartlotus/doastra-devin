"""Verify this complete source capsule and the real160 denominator, without ML."""
from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_kit(root):
    root=Path(root).resolve();manifest=read(root/'KIT_MANIFEST.json')
    if manifest['status']!='LOCAL_INPUT_READY_TOOLS_NOT_RESOURCE_AUTHORITY':
        raise ValueError('Unexpected startup capsule scope')
    seen=set()
    for row in manifest['assets']:
        relative=PurePosixPath(row['path'])
        if (relative.is_absolute() or '..' in relative.parts or '\\' in row['path']
                or row['path'] in seen):
            raise ValueError('Unsafe/duplicate capsule member')
        seen.add(row['path']);p=root/relative
        p.resolve().relative_to(root)
        if p.is_symlink() or p.stat().st_size!=row['bytes'] or sha(p)!=row['sha256']:
            raise ValueError('Capsule file differs: '+row['path'])
    return manifest


def inspect_inputs(root):
    from research.pusht_pool_a160_20261021_v1.common import selection
    root=Path(root);manifest=verify_kit(root)
    result=read(root/'inputs/OLD_RESULT.json');rows=result['units']
    audit=read(root/'inputs/OLD_RAW_ADMISSION.json')['audits']
    contract=read(root/'inputs/POOL_CONTRACT.json')
    selected=selection(rows,audit,contract)
    qualified=Counter(row['condition'] for row in rows if row['status']=='QUALIFIED')
    return dict(status='DATA_READY' if selected else 'DATA_INSUFFICIENT_48_REQUIRED',
                registered=len(rows),outcomes=dict(Counter(row['status'] for row in rows)),
                independently_qualified_by_condition=dict(qualified),selection=selected,
                shortage={c:max(0,48-qualified[c]) for c in ('home','target_x_p030')},
                code_capsule_members=len(manifest['assets']),VM_calls=0,native_calls=0,
                formal_optimizer_updates=0,base24_statistics='NOT_ESTABLISHED')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['inspect','require-training-data','stage-collection-inputs'])
    parser.add_argument('--root',type=Path,required=True)
    args=parser.parse_args();result=inspect_inputs(args.root)
    if args.command=='stage-collection-inputs':
        root=args.root.resolve();target=root/'.runtime/pusht_m2_collect_v4_20261021/HISTORY.json'
        target.parent.mkdir(parents=True,exist_ok=True);data=(root/'inputs/HISTORY.json').read_bytes()
        if target.exists():
            if target.read_bytes()!=data:raise ValueError('Existing history differs; no overwrite')
        else:
            with target.open('xb') as stream:stream.write(data)
        proof=root/'reports/pusht_m2_collect_v4_20261021/OFFLINE_VERIFICATION.json'
        proof.parent.mkdir(parents=True,exist_ok=True)
        content=(root/'inputs/INPUT_READY_PROOFS.json').read_bytes()
        if proof.exists():
            if proof.read_bytes()!=content:raise ValueError('Existing proof differs')
        else:
            with proof.open('xb') as stream:stream.write(content)
        result.update(collection_history_staged_sha256=sha(target),
                      resource_contract='ABSENT_REQUIRES_NEW_EXPLICIT_FINITE_SCOPE',
                      paid_calls=0)
    print(json.dumps(result),flush=True)
    if args.command=='require-training-data' and result['selection'] is None:
        raise SystemExit(3)


if __name__=='__main__':main()
