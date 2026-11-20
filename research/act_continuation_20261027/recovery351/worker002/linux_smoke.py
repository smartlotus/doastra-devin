"""Bounded CPU verification of reused Linux supervisor and archive primitives."""
import json
from pathlib import Path
import sys
import tarfile
from research.act_eval_suffix_kaggle_20261026.prospective_mainline001.owned import supervise, descendants
from research.pusht_formal_act_20261024.portable_unit.provider_persistence import archive_files


def main(destination):
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=False)
    results = []
    for name, code, seconds, expect_error in (
        ('natural', "from pathlib import Path;Path('RAW.txt').write_text('complete')", 2, False),
        ('failed', "from pathlib import Path;Path('RAW.txt').write_text('partial');raise RuntimeError('CPU')", 2, True),
        ('setsid_deadline', "import subprocess,sys,time;from pathlib import Path;Path('RAW.txt').write_text('partial');subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)'],start_new_session=True);time.sleep(60)", .8, True),
    ):
        folder = destination/name
        folder.mkdir()
        error = None
        try:
            with (folder/'PROCESS.log').open('xb') as log:
                supervise([sys.executable,'-c',code],folder/'STOP',seconds,grace=.15,
                          cwd=folder,stdout=log,stderr=log)
        except RuntimeError as exc:
            error = str(exc)
        assert bool(error) == expect_error
        assert not descendants()
        archive = archive_files(folder/'RETURN.tar', {p.name:p for p in folder.iterdir() if p.is_file()})
        with tarfile.open(archive) as tf:
            assert tf.extractfile('RAW.txt').read() in (b'complete',b'partial')
        results.append(dict(case=name,error=error,owned_descendants_remaining=0,raw_archive_verified=True))
    (destination/'RESULT.json').write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps(results))


if __name__ == '__main__':
    main(sys.argv[1])
