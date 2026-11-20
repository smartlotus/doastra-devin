"""Local metadata refusal and same-filesystem materialization checks only."""
import json
import os
from pathlib import Path
import tempfile
from .cloud_inputs import metadata_ready,install_tree
from .inputs import read


def main():
    c=read('plans/act_time_mix_20261021/FORMAL_V1.json')
    try:metadata_ready(Path.cwd(),c,None)
    except ValueError as exc:
        if not str(exc).startswith('UNBOUND published inputs:'):raise
    else:raise AssertionError('Missing actual publication was admitted')
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);stage=root/'stage';target=root/'target';stage.mkdir();target.mkdir()
        (stage/'manifest.json').write_bytes(b'fixture-metadata')
        (target/'manifest.json').write_bytes(b'fixture-metadata')
        (stage/'data').mkdir();(stage/'data/array.bin').write_bytes(bytes(range(64)))
        install_tree(stage,target)
        assert (target/'data/array.bin').read_bytes()==bytes(range(64))
        assert os.path.samefile(stage/'data/array.bin',target/'data/array.bin')
        install_tree(stage,target)
        (target/'manifest.json').write_bytes(b'unrelated-existing')
        try:install_tree(stage,target)
        except ValueError:pass
        else:raise AssertionError('Existing metadata collision overwritten')
        assert (target/'manifest.json').read_bytes()==b'unrelated-existing'
        assert (stage/'manifest.json').read_bytes()==b'fixture-metadata'
    print(json.dumps(dict(status='LOCAL_CLOUD_INPUT_BOUNDARY_CHECKS_PASS',metadata_only_not_training_admission=True,
                         missing_publication_rejected=True,actual_hardlink_install_verified=True,
                         conflicting_existing_metadata_preserved=True,real_data_downloads=0,model_calls=0,VM_calls=0)))


if __name__=='__main__':main()
