"""Retained child outcome and bounded small return bundle; no data-object writes."""
from pathlib import Path
import argparse
import os
import subprocess
import sys
from common import read, write
from small_bundle import prepare


def main(base):
    base = Path(base); config = read(base/'JOB_CONFIG.json')
    context = {k: config[k] for k in ('task_id', 'endpoint', 'notebook_uuid', 'source_packet_sha256',
                                    'pool_contract_id', 'collection_contract_id')}
    with (base/'job_stdout.log').open('xb') as log:
        child = subprocess.Popen([sys.executable, '-B', str(base/'cloud_job.py'), '--base', str(base)],
                                 stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        owner = dict(pid=child.pid, start_ticks=int(Path('/proc/'+str(child.pid)+'/stat').read_text().rsplit(')',1)[1].split()[19]),
                     boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip())
        write(base/'JOB_STARTED.json', owner); code = child.wait(); log.flush(); os.fsync(log.fileno())
    write(base/'JOB_EXIT.json', dict(child=owner, exit_code=code, stdout_closed=True))
    if not (base/'FINAL.json').exists():
        write(base/'FINAL.json', dict(context, status='READER_EXIT_WITHOUT_FINAL', remote_boot_id=owner['boot_id']))
    try:
        manifest = prepare(base, base/'return_packet', context)
        write(base/'RETURN_READY.json', dict(status='CLOSED_SMALL_RETURN_READY',
            manifest='return_packet/RETURN_MANIFEST.json', parts=len(manifest['parts']), **context))
    except Exception as exc:
        write(base/'RETURN_ERROR.json', dict(context, error_type=type(exc).__name__,
                                           status='SMALL_RETURN_PACKAGING_FAILED'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--base', required=True)
    main(parser.parse_args().base)
