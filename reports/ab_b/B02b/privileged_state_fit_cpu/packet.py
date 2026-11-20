"""Prepare a small same-clock privileged-state packet, without fitting."""
from hashlib import sha256, file_digest
import io
import json
from pathlib import Path
import time
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
WORK = ROOT / '.runtime/ab_b_local_20261110/privileged_state_fit_cpu_001'
PREVIOUS = ROOT / '.runtime/ab_b_local_20261110/rgb_context_fit_cpu_001'
AUDIT = HERE.parent / 'privileged_state_audit_cpu/AUDIT_001.json'


def proof(raw):
    return dict(bytes=len(raw), sha256=sha256(raw).hexdigest())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def run():
    started = time.monotonic()
    require(not WORK.exists(), 'preserve original privileged packet')
    audit = json.loads(AUDIT.read_bytes())
    require(audit['status'] == 'SAME_CLOCK_DIAGNOSTIC_STATE_FIELDS_SUPPORTED'
            and audit['deployment_information_admitted'] is False, 'source audit is not eligible')
    manifest_path = ROOT / '.runtime/ops_ab_b_b02a/reports/ab_b/B02a/BOTTLENECK_INPUT_BYTES_001.json'
    manifest_raw = manifest_path.read_bytes()
    require(proof(manifest_raw) == audit['manifest'], 'audited source inventory changed')
    manifest = json.loads(manifest_raw)
    prior_packet = PREVIOUS / 'input/RGB_CONTEXT_INPUT.npz'
    require(proof(prior_packet.read_bytes()) == json.loads((PREVIOUS / 'PACKET_001.json').read_bytes())['packet'],
            'accepted original condition packet changed')
    with np.load(prior_packet, allow_pickle=False) as arrays:
        values = {name: arrays[name].copy() for name in arrays.files}
    baseline = values['conditions'][:, :266].copy()
    minimum, span = values['minimum'], values['span']
    audit_rows = {row['ancestor']: row for row in audit['roots']}
    extras, proofs, cursor = [], [], 0
    for row in manifest['episodes']:
        require(time.monotonic()-started < 60, 'privileged input preparation deadline reached')
        path = ROOT / row['relative_material'] / 'episode.npz'
        with path.open('rb') as stream:
            digest = file_digest(stream, 'sha256').hexdigest()
        require(dict(bytes=path.stat().st_size, sha256=digest) == row['source_episode'], 'audited original episode changed')
        n = row['h6_windows']
        anchors = values['anchors'][cursor:cursor+n]
        require(np.array_equal(anchors, np.arange(0, n*6, 6))
                and all(root == row['ancestor'] for root in values['ancestors'][cursor:cursor+n]), 'source anchor alignment differs')
        with np.load(path, allow_pickle=False) as source:
            fields = {name: source[name][anchors] for name in ('block_xy', 'target_xy', 'block_yaw', 'target_yaw', 'ee_xy')}
            labels = source['action_xy'][:n*6].reshape(n, 6, 2)
        require(np.array_equal(labels, values['labels'][cursor:cursor+n]), 'original future labels changed')
        for name, array in fields.items():
            require(proof(np.ascontiguousarray(array).tobytes()) == audit_rows[row['ancestor']]['decision_anchor_fields'][name],
                    'same-clock audited state bytes changed: ' + name)
        normalized = lambda xy: (xy-minimum)/span*np.float32(2)-np.float32(1)
        block_angle, target_angle = (fields[name].astype(np.float64) for name in ('block_yaw', 'target_yaw'))
        angle_pair = lambda angle: np.stack((np.sin(angle), np.cos(angle)), axis=1).astype(np.float32)
        context = np.concatenate((normalized(fields['block_xy']), normalized(fields['target_xy']),
                                  angle_pair(block_angle), angle_pair(target_angle), normalized(fields['ee_xy']),
                                  (fields['block_xy']-fields['target_xy'])/span*np.float32(2)), axis=1).astype(np.float32)
        require(context.shape == (n, 12) and np.isfinite(context).all(), 'privileged state context differs')
        extras.append(context)
        proofs.append(dict(ancestor=row['ancestor'], partition=row['partition'], windows=n,
                           context=proof(context.tobytes()), maximum_source_clock=int(anchors[-1]),
                           every_context_at_current_anchor=True))
        cursor += n
    context = np.concatenate(extras)
    values['conditions'] = np.concatenate((baseline, context), axis=1).astype('<f4')
    require(cursor == 1168 and values['conditions'].shape == (1168, 278)
            and np.array_equal(values['conditions'][:, :266], baseline), 'original condition prefix differs')
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, value in values.items():
            content = io.BytesIO()
            np.save(content, value, allow_pickle=False)
            info = zipfile.ZipInfo(name+'.npy', date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, content.getvalue(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
    raw = stream.getvalue()
    require(len(raw) <= 2*1024**2 and time.monotonic()-started < 60, 'packet/time budget exceeded')
    WORK.mkdir()
    staging = WORK / 'input'
    staging.mkdir()
    with (staging / 'RGB_CONTEXT_INPUT.npz').open('xb') as out:
        out.write(raw)
    result = dict(schema='ab-b-privileged-state-fit-packet-v1', packet=proof(raw), audit=proof(AUDIT.read_bytes()),
                  source_manifest=proof(manifest_raw), original_condition_prefix=proof(baseline.tobytes()),
                  source_control_packet=proof(prior_packet.read_bytes()),
                  arrays={name: dict(shape=list(value.shape), dtype=str(value.dtype),
                                    **proof(np.ascontiguousarray(value).tobytes())) for name, value in values.items()},
                  train_windows=int(values['train'].sum()), diagnostic_windows=int((~values['train']).sum()),
                  privileged_information=True, deployment_information_admitted=False,
                  context_components=['block_xy2', 'target_xy2', 'block_yaw_sin_cos2', 'target_yaw_sin_cos2',
                                      'achieved_Fixed_Jaw_xy2', 'block_minus_target_xy2'],
                  normalization='XY:2*(xy-original_action_min)/original_action_span-1; deltaXY:2*delta/span; no clipping',
                  angles='Stored float32 radians promoted tofloat64 forsin/cos, finalcontextfloat32',
                  root_proofs=proofs, code=proof(Path(__file__).read_bytes()), plan=proof((HERE / 'PLAN_001.md').read_bytes()),
                  elapsed_seconds=time.monotonic()-started, model_calls=0, optimizer_updates=0, controls=0)
    for path in (WORK / 'PACKET_001.json', staging / 'INPUT_MANIFEST.json'):
        with path.open('x', encoding='utf-8', newline='\n') as out:
            json.dump(result, out, indent=2)
            out.write('\n')
    print(json.dumps({key: value for key, value in result.items() if key not in ('arrays', 'root_proofs')}))


if __name__ == '__main__':
    run()
