"""Read-only, bounded metadata reconciliation; never downloads model payloads."""
import hashlib
import importlib.util
import json
from pathlib import Path
import signal
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]


def main():
    source = ROOT / 'reports/act_time_kaggle_20261026/revision007_launch/source_closure001/drive_transport.py'
    assert hashlib.sha256(source.read_bytes()).hexdigest() == '442887732886fdaa2477aee965194407ab91d961fcb87fa8c7f4e73a9e360bb1'
    spec = importlib.util.spec_from_file_location('original_drive', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    asset_path = ROOT / 'reports/project_status_20261028/act_resume_science019/ASSET_MAP001.json'
    assets = json.loads(asset_path.read_text())
    refs = [('descriptor', assets['dataset']['provider']['descriptor'])]
    refs += [('part_' + str(p['index']), p) for p in assets['dataset']['provider']['parts']]
    refs += [('model_' + k, v['provider']) for k, v in assets['models'].items()]
    refs += [('backbone', assets['backbone']['provider'])]
    output = asset_path.parent / 'REMOTE_METADATA023.json'
    # Exclusive output prevents overwriting a previous observation.
    with output.open('x', encoding='utf-8') as out:
        result = dict(observed_utc=datetime.now(timezone.utc).isoformat(),
                      asset_map_sha256=hashlib.sha256(asset_path.read_bytes()).hexdigest(),
                      scope='metadata only; no full-byte readback or runtime admission',
                      budget_seconds=180, entries=[])
        def timeout(signum, frame):
            raise TimeoutError('metadata observation deadline')
        signal.signal(signal.SIGALRM, timeout)
        signal.alarm(180)
        start = time.monotonic()
        api = module.DriveAPI(module.LocalAuth())
        try:
            for name, ref in refs:
                response = api.request('GET', module.API + 'files/' + module.identifier(ref['file_id']),
                                      params={'fields': module.FIELDS + ',trashed'})
                try:
                    meta = response.json()
                finally:
                    response.close()
                checks = dict(id=meta.get('id') == ref['file_id'],
                              size=int(meta.get('size', -1)) == ref['bytes'],
                              parent=ref['parent_id'] in meta.get('parents', []),
                              line=meta.get('appProperties', {}).get('doastra_line') == ref['line'],
                              recorded_sha=meta.get('appProperties', {}).get('sha256') == ref['sha256'],
                              not_trashed=meta.get('trashed') is False)
                result['entries'].append(dict(asset=name, file_id=ref['file_id'], checks=checks))
                if not all(checks.values()):
                    result['status'] = 'METADATA_MISMATCH'
                    break
            else:
                result['status'] = 'ALL_METADATA_MATCH'
        except Exception as error:
            # Raw network errors may include sensitive request details.
            result['status'] = 'OBSERVATION_INCOMPLETE'
            result['error_type'] = type(error).__name__
        finally:
            signal.alarm(0)
            result['elapsed_seconds'] = round(time.monotonic() - start, 3)
            json.dump(result, out, indent=2)
            out.write('\n')
        print(json.dumps({'status': result['status'], 'observed_assets': len(result['entries'])}))


if __name__ == '__main__':
    main()
