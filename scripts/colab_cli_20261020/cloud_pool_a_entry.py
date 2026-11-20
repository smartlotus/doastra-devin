"""Execute the frozen bootstrap and always record its preparation exit."""
from pathlib import Path
import hashlib
import json
import os
import tarfile
import time

expected = os.environ['PUSHT_POOL_A_PACKAGE_SHA']
expected_contract = os.environ['PUSHT_POOL_A_CONTRACT_ID']
receipt = dict(status='BOOTSTRAP_FAILED_KNOWN', contract_id=expected_contract,
    package_sha256=expected, started_wall=time.time())
try:
    archive = Path('/content/pool_a160_package.tar')
    if hashlib.sha256(archive.read_bytes()).hexdigest() != expected:
        raise ValueError('Frozen cloud payload hash differs before bootstrap')
    with tarfile.open(archive) as packed:
        contract = json.load(packed.extractfile('ROUND2_CONTRACT.json'))
        if contract['contract_id'] != expected_contract:
            raise ValueError('Execution contract differs')
        code = packed.extractfile('pool_a160/bootstrap.py').read()
        identity = next(a for a in contract['assets'] if a['path'] == 'pool_a160/bootstrap.py')
        if hashlib.sha256(code).hexdigest() != identity['sha256']:
            raise ValueError('Frozen bootstrap member hash differs')
    receipt['bootstrap_sha256'] = identity['sha256']
    namespace = dict(__name__='__main__', __file__='/content/pusht_pool_a160_20261021_v1/package/pool_a160/bootstrap.py')
    exec(compile(code, namespace['__file__'], 'exec'), namespace)
    receipt['status'] = 'BOOTSTRAP_COMPLETE'
except BaseException as exc:
    receipt['error'] = dict(type=type(exc).__name__, message=str(exc))
    raise
finally:
    durable = Path('/content/drive/MyDrive/doastra_round2/mainline_pusht')/('pool_'+expected_contract[:16])
    owner = durable/'OWNER.json'
    alive = None
    try:
        if owner.exists():
            record = json.loads(owner.read_text())
            proc = Path('/proc/'+str(record['pid']))
            try:
                alive = b'pool_a160.worker' in (proc/'cmdline').read_bytes()
            except FileNotFoundError:
                alive = False
            receipt['native_owner_pid'] = record['pid']
        else:
            alive = False
    except Exception as exc:
        receipt['owner_observation_error'] = type(exc).__name__
    receipt.update(native_owner_exists=owner.exists(), own_worker_alive=alive, exited_wall=time.time())
    with Path('/content/pool_a160_bootstrap_exit.json').open('w') as out:
        json.dump(receipt, out, indent=2)
        out.flush()
        os.fsync(out.fileno())
