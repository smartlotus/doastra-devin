"""The production independent-read path, also exercised with local HTTP fixtures."""
from pathlib import Path
import io
import json
import time
from research.pusht_dataset192_cloud_20261022.common import write
from research.pusht_dataset192_export_fix_20261023.buffered_get_v6 import BufferedPartsAPI
from research.pusht_dataset192_export_fix_20261023.recover_saved_v5 import read_and_extract
from research.pusht_dataset192_export_fix_20261023.sharded import SCHEMA


def verify_source(source, api_factory, boundary, base, secret_supplier):
    base = Path(base); ref = source['artifact']; boundary.ensure()
    d = ref['descriptor']
    if not 0 < d['bytes'] <= 256*1024: raise ValueError('Bounded descriptor required')
    raw = io.BytesIO(); count = api_factory().verify_bytes(d['file_id'], d['sha256'], d['bytes'], raw)
    if count != d['bytes']: raise ValueError('Descriptor length differs')
    descriptor = json.loads(raw.getvalue())
    if (descriptor.get('transport_schema') != SCHEMA or descriptor['artifact'] != ref['artifact']
            or descriptor['parts'] != ref['parts'] or len(descriptor['parts']) != 41):
        raise ValueError('Original descriptor and ordered part list differ')
    (base/'DESCRIPTOR.json').write_bytes(raw.getvalue())
    first_verified = False
    class ProgressAPI(BufferedPartsAPI):
        def request(self, method, url, **kwargs):
            nonlocal first_verified
            response = super().request(method, url, **kwargs)
            part = self.parts[url.rsplit('/', 1)[-1]]
            if not first_verified:
                if part['index'] != 1: raise ValueError('First full part must precede remaining reads')
                first_verified = True
                write(base/'FIRST_PART_PREFLIGHT.json', dict(status='FIRST_ORIGINAL_PART_FULL_SHA_PASS',
                    part=part, epoch=time.time(), same_required_CPU=True))
            write(base/'STATE.json', dict(stage='INDEPENDENT_PARTS_VERIFIED', completed=part['index'],
                                         total=41, epoch=time.time()))
            return response
    def api(): return ProgressAPI(api_factory, descriptor['parts'], base/'GET_EVIDENCE', secret_supplier())
    proof = read_and_extract(descriptor, api, boundary, base/'SCIENTIFIC_METADATA', source['compute_result']['receipt'])
    if not first_verified: raise ValueError('Actual first-part preflight was not completed')
    return proof
