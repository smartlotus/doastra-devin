"""Verify the real historical full checkpoint without loading a model.

The RUN record supplies the original outer identity; no historical manifest or
segmented-final acceptance is fabricated. A new export must retain that identity.
"""
import ast
import hashlib
import json
from pathlib import Path
import tarfile
from research.pusht_formal_act_20261024.portable_unit.manifest import digest, read, sha

ARCHIVE_SHA = '9962f9934d167ceeb46d9df250a44ac3e3bded3dbfb339f95776138a39fede6b'
EVIDENCE_SHA = 'ed807630ce127e3dcfcb5e04697d4cfb124db4fba23084ebb1f9c888d4140f7c'
CHECKPOINT_SHA = '949023e2315504b432544666b186f9f2532d520e5c32363ce7365055a2eaa5a8'
CHECKPOINT_NAME = 'g_010000_ffcf6bd930c34196af1f8262295837da.pt'
IDENTITY = '1d688bc8a75d996d66a3b44318854e02e81ef0f14d84f70077f6f1aacb674396'
OUTER = '68d6d677ec48b0c9ec149ca543fded586ff9fa57222bc53036d388fe4d3fb78b'
DATA = '8074604ef944a0a8df586a41b199818d272830782254b213aeab84f61162d795'
MODEL_SHA = '48bb02e7818a340f8b4fd0dbb8b29afa1ed4ac3da5f0b02f56ad383cdde31513'
TRAINING = '481f218d73bb9071aa653c8ffc82954822f73d7f6f17f701ab39fc0fd4f4449c'
ITEM = dict(id='dose30_seed886101', dose=30, seed=886101)


def recipe_from_verified_source(path):
    tree = ast.parse(Path(path).read_bytes())
    nodes = [n.value for n in tree.body if isinstance(n, ast.Assign)
             and any(isinstance(t, ast.Name) and t.id == 'RECIPE' for t in n.targets)]
    if len(nodes) != 1 or not isinstance(nodes[0], ast.Call) or not isinstance(nodes[0].func, ast.Name) or nodes[0].func.id != 'dict' or nodes[0].args:
        raise ValueError('Original literal recipe declaration required')
    if any(k.arg is None for k in nodes[0].keywords):
        raise ValueError('No expanded recipe')
    return {k.arg: ast.literal_eval(k.value) for k in nodes[0].keywords}


def validate_metadata(record, run, summary, exported, data, recipe):
    provider = summary['provider']
    if (record['status'] != 'COMMITTED' or record['identity'] != IDENTITY or record['step'] != 10000
            or record['sha256'] != CHECKPOINT_SHA or record['bytes'] != 147477297 or record['object'] != CHECKPOINT_NAME
            or run['formal'] is not True or run['outer_contract'] != OUTER or run['cubeplace_contract'] != DATA
            or record['platform'] != run['platform']
            or summary['status'] != 'FIRST_FORMAL10000_COMPLETE_STUDENT_DELIVERY_PENDING'
            or summary['formal_optimizer_updates'] != 10000 or summary['qualification_optimizer_updates'] != 3
            or provider['status'] != 'B1_FULL_STATE_PROVIDER_VERIFIED'
            or provider['tier'] != 'PROVIDER_API_FULL_BYTE_SHA256_READBACK'
            or provider['sha256'] != ARCHIVE_SHA or provider['bytes'] != 147486720
            or provider['checkpoint_sha256'] != CHECKPOINT_SHA or provider['checkpoint_bytes'] != record['bytes']
            or provider['identity'] != IDENTITY or provider['step'] != 10000
            or provider['file_id'] != '166Yzczd2aKoO6ciBqwCLga9jgmGaBAhD'
            or exported['provider_checkpoint'] != provider or exported['model'] != ITEM
            or exported['model_sha256'] != MODEL_SHA or exported['training_contract'] != TRAINING
            or data['contract_id'] != DATA or digest({k:v for k,v in data.items() if k != 'contract_id'}) != DATA):
        raise ValueError('Original historical model/checkpoint/source identity differs')
    training = dict(schema='doastra.b1.r2.fixed_final_training.v1', recipe=recipe,
                    seed=ITEM['seed'], dose=ITEM['dose'], updates=10000, identity=IDENTITY,
                    data_contract=DATA, outer_contract=run['outer_contract'],
                    normalization_fit_ids=data['data']['fit_ids'], stats_sha256=digest(data['stats']),
                    checkpoint_sha256=record['sha256'])
    if digest(training) != TRAINING:
        raise ValueError('Original training contract cannot be reproduced')
    return training


def inspect(archive, evidence, inputs):
    archive, evidence, inputs = map(Path, (archive, evidence, inputs))
    if sha(archive) != ARCHIVE_SHA or archive.stat().st_size != 147486720 or sha(evidence) != EVIDENCE_SHA:
        raise ValueError('Historical original archive bytes differ')
    with tarfile.open(archive) as stream:
        members = stream.getmembers()
        if len(members) != 3 or {m.name for m in members} != {'FINAL_COMMITTED.json', 'RUN.json', CHECKPOINT_NAME} or not all(m.isfile() for m in members):
            raise ValueError('Exact three historical full-checkpoint members required')
        record = json.load(stream.extractfile('FINAL_COMMITTED.json'))
        run_bytes = stream.extractfile('RUN.json').read()
        run = json.loads(run_bytes)
        with stream.extractfile(CHECKPOINT_NAME) as payload:
            state_sha = hashlib.file_digest(payload, 'sha256').hexdigest()
        if state_sha != CHECKPOINT_SHA or stream.getmember(CHECKPOINT_NAME).size != 147477297:
            raise ValueError('Full historical checkpoint member differs')
    with tarfile.open(evidence) as stream:
        summary = json.load(stream.extractfile('TRAINING_RESULT.json'))
        exported = json.load(stream.extractfile('first_inference.EXPORT.json'))
    if hashlib.sha256(run_bytes).hexdigest() != summary['provider']['run_manifest_sha256']:
        raise ValueError('Original RUN bytes differ from provider evidence')
    manifest = read(inputs / 'manifest.json')
    if manifest['contract_id'] != '89796c7ec0c9cc9fb867ce88ffe69536cbbb6d96a040729f1ca753dd572ac34b' or digest({k:v for k,v in manifest.items() if k != 'contract_id'}) != manifest['contract_id']:
        raise ValueError('Original input identity differs')
    # Existing source and dataset identities are retained; no import/model load.
    for asset in manifest['assets']:
        name = asset['relative_path']
        path = (inputs / name).resolve()
        path.relative_to(inputs.resolve())
        if name.endswith('.py') or name == 'cubeplace_contract.json':
            if path.stat().st_size != asset['size_bytes'] or sha(path) != asset['sha256']:
                raise ValueError('Original inference source differs')
    data = read(inputs / 'cubeplace_contract.json')
    recipe = recipe_from_verified_source(inputs / 'cubeplace_unit/adapter.py')
    training = validate_metadata(record, run, summary, exported, data, recipe)
    return dict(status='HISTORICAL_SOURCE_FULL_SHA_AND_TRAINING_IDENTITY_PASS',
                record=record, run=run, summary=summary, prior_export=exported,
                training_contract=training, archive_sha256=ARCHIVE_SHA,
                evidence_sha256=EVIDENCE_SHA, model_sha256=MODEL_SHA,
                model_loads=0, optimizer_updates=0, provider_calls=0,
                original_inference_archive_recovered=False)
