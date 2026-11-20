"""Original serializer applied to verified historical state; no retraining.

The existing bounded CPU supervisor must invoke this in its exact environment.
This module does not allocate a VM, install packages or fabricate old receipts.
"""
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
from . import source
from research.b1_remaining_kaggle_20261025.paired_evaluation001.export_cpu001.revision005.serializer_adapter import serialize, SOURCE_SHA
from research.pusht_formal_act_20261024.portable_unit.manifest import read, sha, verify


def save(path, value):
    with Path(path).open('x', encoding='utf8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def export(archive, evidence, inputs, destination):
    archive, evidence, inputs, destination = map(lambda p: Path(p).resolve(), (archive, evidence, inputs, destination))
    proof = source.inspect(archive, evidence, inputs)
    outer = verify(inputs)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('CPU-only supervisor environment required')
    for key, expected in outer['runtime']['versions'].items():
        if importlib.metadata.version(key) != expected:
            raise ValueError('Original environment required: ' + key)
    if shutil.disk_usage(destination.parent).free < 3 * 1024**3 + 270 * 1024**2:
        raise OSError('Original floor plus full-state and inference reserve required')
    destination.mkdir(exist_ok=False)
    counts = dict(torch_load_calls=0, model_constructions=0, forward_calls=0,
                  forward_anchors=0, native_calls=0, provider_calls=0, gpu_calls=0,
                  optimizer_updates=0)
    save(destination / 'ATTEMPT.json', dict(historical_archive_sha256=source.ARCHIVE_SHA,
         original_evidence_sha256=source.EVIDENCE_SHA, automatic_replay=False,
         historical_training_identity=source.IDENTITY, new_export=True))
    try:
        checkpoint = destination / source.CHECKPOINT_NAME
        with tarfile.open(archive) as stream:
            with stream.extractfile(source.CHECKPOINT_NAME) as inp, checkpoint.open('xb') as out:
                shutil.copyfileobj(inp, out)
        if sha(checkpoint) != source.CHECKPOINT_SHA:
            raise ValueError('Staged historical state differs')
        save(destination / 'ORIGINAL_COMMITTED.json', proof['record'])
        save(destination / 'ORIGINAL_RUN.json', proof['run'])
        save(destination / 'ORIGINAL_TRAINING_SUMMARY.json', proof['summary'])
        save(destination / 'ORIGINAL_EXPORT_RECEIPT.json', proof['prior_export'])
        sys.path.insert(0, str(inputs))
        from cubeplace_unit import inference_export as original
        if sha(original.__file__) != SOURCE_SHA or Path(original.__file__).resolve().parent != inputs / 'cubeplace_unit':
            raise ValueError('Exact original serializer source required')
        import torch
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        real_load, real_model = torch.load, original.vendor_model.model
        def load(*args, **kwargs):
            if counts['torch_load_calls']:
                raise RuntimeError('One historical state load only')
            counts['torch_load_calls'] += 1
            return real_load(*args, **kwargs)
        def model(*args, **kwargs):
            if counts['model_constructions']:
                raise RuntimeError('One CPU model construction only')
            counts['model_constructions'] += 1
            policy = real_model(*args, **kwargs)
            forward = policy.predict_action_chunk
            def predict(batch):
                if counts['forward_calls']:
                    raise RuntimeError('One CPU probe only')
                counts['forward_calls'] += 1
                counts['forward_anchors'] += int(next(iter(batch.values())).shape[0])
                return forward(batch)
            policy.predict_action_chunk = predict
            return policy
        # The new result is explicitly a bridge from original evidence, not an
        # invented historical model RESULT or segmented acceptance receipt.
        result = dict(schema='doastra.b1.historical_reexport007.result.v1',
                      status='COMPLETE_FIXED_FINAL', step=10000, identity=source.IDENTITY,
                      sampled_windows=40000, historical_summary=proof['summary'],
                      historical_evidence_archive_sha256=source.EVIDENCE_SHA,
                      provenance='NEW_EXPORT_FROM_ORIGINAL_COMMITTED_FULL_STATE')
        training_outer = dict(contract_id=proof['run']['outer_contract'])
        data = read(inputs / 'cubeplace_contract.json')
        torch.load, original.vendor_model.model = load, model
        try:
            value = serialize(original, inputs, destination, source.ITEM['id'], destination / 'inference',
                              training_outer, data, result, proof['record'], checkpoint,
                              destination / 'ORIGINAL_COMMITTED.json')
        finally:
            torch.load, original.vendor_model.model = real_load, real_model
        if value['training_contract'] != source.TRAINING or value['model_sha256'] != source.MODEL_SHA:
            raise ValueError('Historical tensor/training identity did not reproduce')
        expected = dict(torch_load_calls=1, model_constructions=1, forward_calls=1,
                        forward_anchors=2, native_calls=0, provider_calls=0, gpu_calls=0,
                        optimizer_updates=0)
        if counts != expected:
            raise ValueError('Finite CPU export counts differ')
        original.verify(destination / 'inference')
        # Independently read the complete pack back and compare every member to
        # its locally verified inference asset. Do not claim the old pack SHA.
        import hashlib
        folder = destination / 'inference'
        names = {p.relative_to(folder).as_posix() for p in folder.rglob('*') if p.is_file()}
        with tarfile.open(value['archive'], 'r:gz') as stream:
            members = stream.getmembers()
            if len(members) != len(names) or {m.name for m in members} != names:
                raise ValueError('New archive membership differs')
            for member in members:
                if not member.isfile():
                    raise ValueError('Only regular archive members')
                with stream.extractfile(member) as inp:
                    actual = hashlib.file_digest(inp, 'sha256').hexdigest()
                if member.size != (folder / member.name).stat().st_size or actual != sha(folder / member.name):
                    raise ValueError('New archive member differs')
        if shutil.disk_usage(destination).free < 3 * 1024**3:
            raise OSError('Original disk floor crossed')
        receipt = dict(status='HISTORICAL_MODEL_REEXPORTED_ORIGINAL_TENSOR_IDENTITY_VERIFIED',
                       output=value, counts=counts, source_archive_sha256=source.ARCHIVE_SHA,
                       prior_inference_archive_sha256=proof['prior_export']['sha256'],
                       original_inference_archive_recovered=False, new_archive=True,
                       original_serializer_sha256=SOURCE_SHA, native_evaluated=False,
                       scientific_learning_claim=False)
        save(destination / 'BRIDGE_RECEIPT.json', receipt)
        return receipt
    except Exception as error:
        save(destination / 'FAILURE.json', dict(error_type=type(error).__name__, counts=counts,
                                              automatic_replay=False))
        raise
