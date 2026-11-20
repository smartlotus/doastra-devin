"""Cloud-only A04 journal and optimizer-artifact audit; zero native or training calls."""
import gzip
import hashlib
import io
import json
import math
import tarfile


def sha(body):
    return hashlib.sha256(body).hexdigest()


def check_branch(records, row, action, meta):
    slot, branch = row['slot'], row['branches'][action]
    cut = slot['control']
    if records[0] != dict(kind='restore', cut_identity=row['cut_identity'], intervention=action):
        raise ValueError('A04 branch restored another cut or intervention')
    plan = meta['queue']['old' if action == 'continue' else 'new']
    controls, query_controls, first, last, invalid, terminal = [], [], None, None, None, None
    for record in records[1:]:
        kind = record['kind']
        expected = cut+len(controls)
        if kind == 'query':
            if (record['plan']['queried_at'] != expected or expected <= cut
                    or (expected-cut-1) % 6 or expected in query_controls):
                raise ValueError('A04 branch query differs from common frozen clock')
            plan = record['plan']
            if plan['source_id'] != slot['source_id'] or plan['available_at'] != expected:
                raise ValueError('A04 query source or arrival differs')
            query_controls.append(expected)
        elif kind in ('control', 'invalid_action'):
            if record['control'] != expected:
                raise ValueError('A04 branch control sequence differs')
            if expected > cut and (expected-cut-1) % 6 == 0 and expected not in query_controls:
                raise ValueError('A04 common-clock query missing')
            lane = expected-plan['queried_at']
            if (not 0 <= lane < 6 or record['lane'] != lane or record['plan_id'] != plan['plan_id']
                    or record['action'] != plan['actions'][lane]):
                raise ValueError('A04 selected action is not its time-aligned plan lane')
            if kind == 'invalid_action':
                invalid = record
                xy = record['action']
                if .075 <= xy[0] <= .39 and -.17 <= xy[1] <= .17:
                    raise ValueError('A04 envelope failure contains a legal action')
            else:
                if (record['truth_before']['control'] != expected or record['truth_after']['control'] != expected+1
                        or not math.isclose(record['truth_after']['time']-record['truth_before']['time'], .1, abs_tol=1e-10)):
                    raise ValueError('A04 native journal time differs')
                if first is None:
                    first = record
                last = record
                controls.append(record)
        elif kind == 'terminal':
            terminal = record
        else:
            raise ValueError('Unexpected A04 technical or duplicate branch record')
    if (terminal is None or terminal != records[-1] or terminal['status'] != branch['status']
            or terminal['reason'] != branch['reason'] or terminal['completed_controls'] != len(controls)
            or branch['completed_controls'] != len(controls) or first is None):
        raise ValueError('A04 terminal outcome differs from committed compact')
    success = any(record['terminated'] for record in controls)
    if success != branch['full_success'] or (success and not last['terminated']):
        raise ValueError('A04 success flag differs from native journal')
    if invalid is not None and terminal['reason'] != 'SELECTED_ACTION_OUTSIDE_ENVELOPE':
        raise ValueError('A04 envelope failure classification differs')
    return dict(status=branch['status'], reason=terminal['reason'], controls=len(controls),
        first_action=first['action'], first_truth_before=first['truth_before'],
        last_control=last['control'], last_truth_after=last['truth_after'],
        query_controls=query_controls, invalid_action=invalid)


def audit(path, accepted):
    receipt, result = accepted['archive'], accepted['result']
    spec, manifest = accepted['audit_spec'], accepted['archive_manifest']
    if (receipt['provider_readback'] != 'FULL_BYTE_SHA256_PASS' or path.stat().st_size != receipt['bytes']
            or spec['binding'] != result['binding'] or spec['run_id'] != result['run_id']):
        raise ValueError('A04 audit requires exact accepted archive and frozen specification')
    with path.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != receipt['sha256']:
            raise ValueError('A04 archive SHA-256 differs')
    indexed = {member['name']: member for member in manifest}
    if len(indexed) != len(manifest) or len(indexed) > 192:
        raise ValueError('A04 archive manifest differs')
    rows = result['pair_labels']['rows']
    selected = [row for row in rows if row['label'] not in (0, None)]
    missing = [row for row in rows if row['label'] is None]
    wanted = {'AB_A_PAIR_RESULT.json', 'BUDGET.json', 'PAIR_LABELS.json', 'TRAINING_INPUT.json', 'TRAINING_RESULT.json'}
    for row in selected:
        wanted.add(f"CUT_{row['slot']['cut_id']}.json")
        wanted.update(branch['evidence'] for branch in row['branches'].values())
    wanted.update(f"capture_{row['slot']['root_id']}.jsonl.gz" for row in missing)
    for endpoint in result['training']['endpoints']:
        wanted.add(endpoint['checkpoint']['file'])
    bodies, seen = {}, set()
    with tarfile.open(path, 'r|gz') as archive:
        for member in archive:
            expected = indexed.get(member.name)
            if (member.name in seen or expected is None or not member.isfile() or member.size != expected['bytes']):
                raise ValueError('A04 archive member inventory differs')
            seen.add(member.name)
            digest, blocks = hashlib.sha256(), []
            with archive.extractfile(member) as source:
                while block := source.read(1024**2):
                    digest.update(block)
                    if member.name in wanted:
                        blocks.append(block)
            if digest.hexdigest() != expected['sha256']:
                raise ValueError('A04 archive member digest differs')
            if blocks:
                bodies[member.name] = b''.join(blocks)
    if seen != set(indexed) or not wanted <= set(bodies):
        raise ValueError('A04 archive lacks required journals or optimizer state')
    for name, expected in (('AB_A_PAIR_RESULT.json', result), ('BUDGET.json', result['counts']),
                            ('PAIR_LABELS.json', result['pair_labels']), ('TRAINING_RESULT.json', result['training']),
                            ('TRAINING_INPUT.json', result['training']['input'])):
        if json.loads(bodies[name]) != expected:
            raise ValueError('A04 archived compact differs from acceptance')
    pairs = []
    for row in selected:
        cut_id = row['slot']['cut_id']
        meta = json.loads(bodies[f'CUT_{cut_id}.json'])
        if (meta['cut_identity'] != row['cut_identity'] or meta['features'] != row['features']
                or indexed[f'CUT_{cut_id}.npz']['sha256'] != row['cut_identity']['native_sha256']):
            raise ValueError('A04 cut identity or features differ')
        branches = {}
        for action, branch in row['branches'].items():
            body = bodies[branch['evidence']]
            if sha(body) != branch['evidence_sha256']:
                raise ValueError('A04 branch evidence digest differs')
            records = [json.loads(line) for line in gzip.decompress(body).splitlines()]
            branches[action] = check_branch(records, row, action, meta)
        if branches['continue']['first_truth_before'] != branches['replace']['first_truth_before']:
            raise ValueError('A04 branches do not start from identical physical truth')
        pairs.append(dict(cut_id=cut_id, root_id=row['slot']['root_id'], head=row['slot']['head'], label=row['label'],
            shared_cut_identity=row['cut_identity'], observation_sha256=meta['observation_sha256'],
            first_actions_differ=branches['continue']['first_action'] != branches['replace']['first_action'], branches=branches))
    missing_details = []
    for row in missing:
        records = [json.loads(line) for line in gzip.decompress(bodies[f"capture_{row['slot']['root_id']}.jsonl.gz"]).splitlines()]
        successes = [record['control']+1 for record in records if record['kind'] == 'control' and record['terminated']]
        if (len(successes) != 1 or successes[0] > row['slot']['control']
                or 'CAPTURE_ORIGINAL_NATIVE_FULL_SUCCESS' not in row['missing_reasons']):
            raise ValueError('Missing A04 cut is not explained by parent native success')
        missing_details.append(dict(slot=row['slot'], parent_first_success_control=successes[0],
                                    reasons=row['missing_reasons']))
    # Forward-only computation remains in this cloud CPU audit. Never train or
    # restore the native simulator, and never download checkpoint bytes to host.
    import torch
    import numpy as np
    torch.set_num_threads(1)
    inputs = result['training']['input']
    by_id = {row['slot']['cut_id']: row for row in rows}
    x = np.asarray([by_id[cut_id]['features'] for cut_id in inputs['validation_cut_ids']], dtype=np.float32)
    x = torch.from_numpy(((x-np.asarray(inputs['center']))/np.asarray(inputs['scale'])).astype(np.float32))
    endpoint_audits = []
    for endpoint in result['training']['endpoints']:
        checkpoint = torch.load(io.BytesIO(bodies[endpoint['checkpoint']['file']]), map_location='cpu', weights_only=True)
        if (checkpoint['seed'] != endpoint['seed'] or checkpoint['updates'] != 1000
                or checkpoint['binding'] != endpoint['checkpoint']['binding']
                or not checkpoint['optimizer']['state'] or 'sampler_rng' not in checkpoint or 'torch_rng' not in checkpoint):
            raise ValueError('A04 optimizer/sampler recovery state is incomplete')
        state = checkpoint['model']
        with torch.inference_mode():
            scores = torch.nn.functional.linear(torch.relu(torch.nn.functional.linear(x,state['0.weight'],state['0.bias'])),
                                                state['2.weight'],state['2.bias']).squeeze(1).tolist()
        error = max(abs(score-row['score']) for score,row in zip(scores,endpoint['validation'],strict=True))
        if error > 1e-6:
            raise ValueError('A04 validation scores differ from archived model forward')
        endpoint_audits.append(dict(seed=endpoint['seed'], updates=checkpoint['updates'], maximum_score_error=error,
            checkpoint_sha256=sha(bodies[endpoint['checkpoint']['file']]), optimizer_and_rng_present=True))
    return dict(status='A04_ARCHIVE_JOURNAL_AUDIT_PASS',run_id=result['run_id'],binding=spec['binding'],
        drive_file_id=receipt['file_id'],archive_sha256=receipt['sha256'],verified_members=len(seen),
        discordant_pairs=pairs,missing_cuts=missing_details,endpoint_audits=endpoint_audits,
        forward_tolerance_abs=1e-6,native_calls=0,optimizer_updates=0,automatic_replay=False)
