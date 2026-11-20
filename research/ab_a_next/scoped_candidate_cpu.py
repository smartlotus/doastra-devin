"""Screen predeclared native home resets against the scoped historical inputs."""

from collections import Counter
import hashlib
import json
import lzma
from pathlib import Path
import tarfile
import time

import frozen_rng_cpu as frozen
import native_reset_cpu as native
import numpy as np
import prospective_admission as original
from reset_configuration_cpu import same_configuration
import scoped_admission as scoped


def archive_member(parent, deadline):
    """Read one member from an exact cloud archive named in the durable receipt."""
    archive, member = parent['archive'], parent['member']
    if time.monotonic() >= deadline:
        raise TimeoutError('Candidate input deadline reached')
    path = frozen.exact_file(archive['name'], archive)
    with tarfile.open(path, 'r:gz') as stream:
        matching = [entry for entry in stream if entry.name == member['name']]
        if len(matching) != 1 or not matching[0].isfile() or matching[0].size != member['bytes']:
            raise ValueError('Exact accepted member is missing in the cloud archive')
        with stream.extractfile(matching[0]) as reader:
            body = reader.read(member['bytes']+1)
    if len(body) != member['bytes'] or hashlib.sha256(body).hexdigest() != member['sha256']:
        raise ValueError('Cloud member byte hash differs')
    return body


def packed_json(body):
    archive = lzma.LZMADecompressor(format=lzma.FORMAT_XZ, memlimit=128*1024**2)
    result = archive.decompress(body, max_length=24*1024**2)
    if not archive.eof or archive.unused_data:
        raise ValueError('Bounded legacy catalog stream required')
    return json.loads(result)


def screen(work, inputs, states, legacy, reconstruction, deadline):
    catalog = legacy['catalog']
    if legacy['unknown_units'] != list(scoped.ACT_UNKNOWN_IDS):
        raise ValueError('Both ACT UNKNOWN identities required')
    state_pin = dict(id='SCOPED_NATIVE_RESET_RECORDS', path='NATIVE_RESET_RECORDS.json', bytes=len(states),
                     sha256=hashlib.sha256(states).hexdigest())
    reconstruction_pin = inputs['reconstruction']['member']
    recon_ref = dict(source_id='SCOPED_CAPTURE_RECONSTRUCTION', selector='$')
    recon_src = dict(id=recon_ref['source_id'], path=reconstruction_pin['name'],
                    bytes=reconstruction_pin['bytes'], sha256=reconstruction_pin['sha256'])
    sources = legacy['evaluation_sources'] + [state_pin, recon_src]
    trust = legacy['trusted_evidence'] + [dict(recon_ref, kind=scoped.RECONSTRUCTION_KIND,
                                            record_sha256=original.canonical_sha256(reconstruction))]
    ref_table = dict(record=reconstruction, evidence=recon_ref)
    rows = json.loads(states)['rows']
    plan = inputs['table']['rows']
    if len(rows) != len(plan) or any(any(row.get(key) != val for key, val in spec.items())
                                    for row, spec in zip(rows, plan, strict=True)):
        raise ValueError('Materialized initial states differ from the exact ordered plan')
    recent = [row for row in rows if row['role'] == 'RECENT_B_WITNESS']
    candidate_rows = rows[len(recent):]
    if len(recent) != 9 or len(candidate_rows) != 320:
        raise ValueError('Candidate and cross-line witness population differs')
    accepted = []
    counts = Counter()
    recent_hashes = {r['historical_native_sha256'] for r in recent}
    recent_seeds = {r['reset_seed'] for r in recent}
    with (work/'PRECHECK.jsonl').open('x', encoding='utf8') as stream:
        for candidate in candidate_rows:
            if time.monotonic() >= deadline or (Path('/kaggle/working')/'STOP').exists() or (work/'STOP').exists():
                raise TimeoutError('Candidate screening stopped at a row boundary')
            record = {key: candidate[key] for key in ('id', 'reset_seed', 'native_fields', 'native_vector_sha256')}
            record.update(context=original.CONTEXT, provenance=dict(source_ids=[state_pin['id']]))
            evidence = dict(source_id=state_pin['id'], selector=f"$.rows[{candidate['order']+len(recent)}]")
            bound = dict(record=record, evidence=evidence)
            candidate_index = dict(evidence, kind='ACTUAL_NATIVE_CANDIDATE', record_sha256=original.canonical_sha256(record))
            outcome = scoped.evaluate_candidate(catalog, bound, ref_table, sources, trust + [candidate_index],
                reconstruction_pin=reconstruction_pin, capture_source=inputs['capture_source'])
            fields = candidate['native_fields']
            overlaps = [row['id'] for row in recent if same_configuration(fields, row['native_fields'])]
            prior = [row['id'] for row in accepted if same_configuration(fields, row['native_fields'])]
            status = outcome['status']
            if candidate['reset_seed'] in recent_seeds:
                status = 'REJECTED_RECENT_B_SEED'
            elif candidate['native_vector_sha256'] in recent_hashes or overlaps:
                status = 'REJECTED_RECENT_B_GEOMETRY'
            elif prior:
                status = 'REJECTED_DUPLICATE_PROSPECTIVE_GEOMETRY'
            elif status == 'SCOPED_TECHNICAL_PRECHECK_CLEAR_NOT_ADMITTED':
                accepted.append(candidate)
            counts[status] += 1
            witness_hits = {k: outcome[k] for k in ('direct_native_collisions',
                            'conservative_projection_collisions', 'conditional_reconstruction_collisions')}
            stream.write(json.dumps(dict(id=candidate['id'], order=candidate['order'], reset_seed=candidate['reset_seed'],
                status=status, native_vector_sha256=candidate['native_vector_sha256'], recent_B_witnesses=overlaps,
                prospective_duplicates=prior, **witness_hits), separators=(',', ':'), allow_nan=False)+'\n')
            stream.flush()
    return dict(status='SCOPED_ACTUAL_CANDIDATE_PRECHECK_COMPLETE', candidate_rows=len(candidate_rows),
        precheck_clear_rows=len(accepted), outcome_free_counts=dict(counts),
        recent_B_reference_count=len(recent), recent_B_full_state_matches=sum(
            row['native_vector_sha256'] == row['historical_native_sha256'] for row in recent),
        legacy_scope_unresolved=catalog['coverage']['unresolved'], preserved_UNKNOWN_ids=list(scoped.ACT_UNKNOWN_IDS),
        numpy_version=np.__version__, formal_roots_selected=False, admitted=False, execution_enabled=False,
        automatic_replay=False)


def run(work, inputs, deadline):
    legacy = packed_json(archive_member(inputs['legacy_catalog'], deadline))
    reconstruction = json.loads(archive_member(inputs['reconstruction'], deadline))
    table_path = work/'RESET_TABLE.json'
    with table_path.open('x', encoding='utf8') as stream:
        json.dump(inputs['table'], stream, separators=(',', ':'))
    audit = native.run(work, inputs['native'], deadline, table_path=table_path,
                       worker_script='scoped_candidate_worker.py')
    if audit['status'] != 'SCOPED_RESET_STATES_MATERIALIZED':
        raise ValueError('Pinned candidate reset failed; preserve the same native ledger')
    return screen(work, inputs, (work/'NATIVE_RESET_RECORDS.json').read_bytes(), legacy, reconstruction, deadline)
