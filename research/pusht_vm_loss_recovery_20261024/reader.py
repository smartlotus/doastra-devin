"""Full-byte single-capsule recovery audit; retains metadata only, never torch loads."""
import hashlib
import io
import json
import tarfile
import time
import uuid


def verify(api,reference,expected,boot_id,stop=lambda:False):
    for value in (boot_id,expected['producer_boot_id']):
        if not isinstance(value,str) or str(uuid.UUID(value))!=value:
            raise ValueError('Canonical boot UUID required')
    if boot_id==expected['producer_boot_id']:raise ValueError('Independent verifier boot required')
    if (reference['file_id']!=expected['file_id'] or reference['bytes']!=expected['archive_bytes']
            or reference['sha256']!=expected['archive_sha256']):
        raise ValueError('Original recovery archive binding differs')
    started=time.time()
    class Sink:
        def __init__(self):self.count=0;self.prefix=bytearray();self.hash=hashlib.sha256()
        def write(self,data):
            if stop():raise RuntimeError('Scoped STOP during original object read')
            self.count+=len(data)
            if self.count>reference['bytes']:raise ValueError('Original archive length exceeded')
            self.hash.update(data)
            if len(self.prefix)<16384:self.prefix.extend(data[:16384-len(self.prefix)])
            return len(data)
    sink=Sink()
    if stop():raise RuntimeError('Scoped STOP before original object read')
    count=api.verify_bytes(reference['file_id'],reference['sha256'],reference['bytes'],sink)
    if count!=reference['bytes'] or sink.count!=count or sink.hash.hexdigest()!=reference['sha256']:
        raise ValueError('Full independent archive readback differs')
    metadata={};hashes={}
    with tarfile.open(fileobj=io.BytesIO(sink.prefix),mode='r|') as archive:
        for index in range(2):
            member=archive.next()
            if (member is None or not member.isfile() or member.name not in ('FINAL_COMMITTED.json','RUN.json')
                    or member.name in metadata or not 0<member.size<8192):
                raise ValueError('Original leading metadata inventory differs')
            data=archive.extractfile(member).read();hashes[member.name]=hashlib.sha256(data).hexdigest()
            metadata[member.name]=json.loads(data)
    if hashes!=expected['metadata_sha256']:raise ValueError('Discovery and full-read original metadata differ')
    receipt,run=metadata['FINAL_COMMITTED.json'],metadata['RUN.json']
    if (receipt['step']!=expected['step'] or run['item']['id']!=expected['model_id']
            or run['training_contract_id']!=expected['training_contract_id']
            or receipt['identity']!=run['identity']):raise ValueError('Original scientific identity differs')
    return dict(status='ORIGINAL_CAPSULE_FULL_BYTE_SHA_VERIFIED_NOT_RESTORED',file_id=reference['file_id'],
        bytes=count,sha256=sink.hash.hexdigest(),metadata=metadata,metadata_sha256=hashes,
        verifier_boot_id=boot_id,producer_boot_id=expected['producer_boot_id'],
        started_epoch=started,completed_epoch=time.time(),weight_bytes_landed=0,model_loads=0,
        optimizer_updates=0,native_calls=0,original_objects_written=0)
