"""Bind the two completed original models; never import their run counters."""
from pathlib import Path
from research.b1_remaining_20261024 import completed_prefix as first
from research.b1_remaining_20261024.readback import validate_archive
from research.pusht_formal_act_20261024.portable_unit.manifest import read, sha, atomic

ROOT = Path(__file__).resolve().parents[2]
SOURCES = {
    'first_acceptance': ('.runtime/b1_remaining_20261024/integration003/package/evidence/predecessor/FINAL_ACCEPTANCE_RECOVERED.json', 'aff9223e7f2ff5728478a4613dd0586bed44d57e59a38ea1982f15eba27b4ffb'),
    'first_archive': ('.runtime/b1_remaining_20261024/integration003/package/evidence/predecessor/STUDENT_RESULT.tar', 'ed807630ce127e3dcfcb5e04697d4cfb124db4fba23084ebb1f9c888d4140f7c'),
    'second_acceptance': ('reports/b1_remaining_20261024/successor004/run/FINAL_ACCEPTANCE.json', '976201bc5fcf3d44b67b082f039286216105c00afff8e71828b2bbee5d853e65'),
    'second_archive': ('.runtime/b1_remaining_20261024/private_successor004/TRAINING_OUTPUTS.tar', '8a3da5adc199aa2151252db87ca35d4dba18c47b6e28ebd0c27614feb147556e'),
}


def verify(root=ROOT):
    paths = {}
    for key, (name, expected) in SOURCES.items():
        p = Path(root) / name
        if sha(p) != expected:
            raise ValueError('Original predecessor evidence changed: ' + key)
        paths[key] = p
    proof = first.verify(paths['first_acceptance'], paths['first_archive'],
                         SOURCES['first_acceptance'][1],
                         {'experiment': {'model_order': first.ORDER}})
    a = read(paths['second_acceptance'])
    f, release = a['final'], a['release']
    if a['status'] != 'NEXT_MODEL_PROVIDER_AND_GROUP_VERIFIED' or release['status'] != 'RELEASE_CONFIRMED':
        raise ValueError('Second original run not accepted/released')
    for k in ('endpoint', 'notebook_uuid'):
        if a[k] != f[k] or a[k] != release[k]:
            raise ValueError('Original owner identity mismatch')
    if (f['status'] != 'B1_NEXT_MODEL_PROVIDER_SAVED_GROUP_CLOSED'
            or f['actual_formal_updates'] != 10000 or f['qualification_updates'] != 3
            or f['child_exit']['exit_code'] != 0
            or f['child_tree']['status'] != 'EXACT_CHILD_PROCESS_GROUP_EMPTY'
            or f['child_tree']['members'] != []
            or a['provider'] != f['training_delivery']['provider']):
        raise ValueError('Original second-model completion differs')
    second = validate_archive(paths['second_archive'], f['training_delivery'])
    return dict(status='TWO_EXTERNAL_MODELS_VERIFIED_NOT_LAUNCH_ADMISSION',
                original_order=first.ORDER, completed_models=first.ORDER[:2],
                remaining_models=first.ORDER[2:], historical_formal_updates=20000,
                remaining_formal_updates=40000, new_run_completed=[], new_run_optimizer_updates=0,
                initialization='FRESH_PER_MODEL_ORIGINAL_SEED_NO_PRETRAINED_BACKBONE',
                checkpoint_warmstart=False, first_proof=proof, second_proof=second,
                evidence={k:dict(path=v[0],sha256=v[1]) for k,v in SOURCES.items()})


if __name__ == '__main__':
    result = verify()
    atomic(ROOT/'reports/b1_remaining_kaggle_20261025/COMPLETED_PREFIX_001.json', result)
    print(result['status'])
