"""Train only the next registered model, then export in a closed subprocess."""
from pathlib import Path
import argparse
import sys
from .training_sequence import train_next
from research.b1_formal30_20261024.cold_start import command
from research.b1_formal30_20261024.runtime import create,prepare_child
from research.pusht_formal_act_20261024.portable_unit.manifest import read


def run(base,python,package):
    base,package=Path(base).resolve(),Path(package).resolve()
    train_next(base,python,package)
    outer=read(package/'manifest.json');_,boundary=create(package,outer)
    prepare_child(boundary)
    command(base,'NEXT_EXPORT',[python,'-B','-m','research.b1_remaining_20261024.model_export',
        '--base',base,'--root',package,'--destination',base/'first_inference'],boundary,cwd=package)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base',required=True);p.add_argument('--package',required=True)
    a=p.parse_args();run(a.base,sys.executable,a.package)
