"""Qualify executed labels from the fixed, completed N26 recovery only."""
import hashlib
import numpy as np
from research.skill_recovery import common
from research.banked_rotation import config
from .n26_result import OUT, require


def main():
    cfg = config.load()
    config.validate(cfg)
    audit = common.read_json(OUT / 'N26_RAW_AUDIT.json')
    require(audit['status'] == 'PASS_COMMITTED_EVIDENCE', 'raw audit missing')
    # This is the first previously fixed case, not a new reset selection or a
    # replacement attempt to complete the missing N26 matrix.
    cell = next(c for c in cfg['cells'] if c['model'] == 'candidate_6101' and c['cut_name'] == 'late')
    teacher, trace = common.episode_unit(config.RUN / 'evaluation', 'evaluation', cell['id'] + '|teacher')
    student, student_trace = common.episode_unit(config.RUN / 'evaluation', 'evaluation', cell['id'] + '|student')
    require(teacher['success'] and not student['success'], 'fixed source not a successful paired recovery')
    samples = []
    labels = []
    masks = []
    for query in teacher['queries']:
        row, arrays = common.episode_unit(config.RUN / 'evaluation', 'teacher_queries', query['key'])
        count = query['valid_lanes']
        mask = np.zeros((6, 2), dtype=np.float32)
        mask[:count] = 1
        masks.append(mask)
        labels.append(arrays['label'])
        stem = hashlib.sha256(query['key'].encode()).hexdigest()
        folder = config.RUN / 'evaluation/units/teacher_queries'
        samples.append({'key': query['key'], 'step': query['step'], 'valid_lanes': count,
            'query_file': str(folder / (stem + '.npz')), 'query_sha256': query['sha256'],
            'receipt_file': str(folder / (stem + '.json')), 'receipt_sha256': common.sha256_file(folder / (stem + '.json')),
            'input_sha256': row['input_sha256'], 'input_source': row['input_source'],
            'yaw_error_deg': float(trace['yaw_error_deg'][query['step']]),
            'distance_mm': float(trace['dxy'][query['step']] * 1000)})
    require(len(samples) == 50 and sum(s['valid_lanes'] for s in samples) == 295, 'executed source coverage')
    first_step = cell['cut_step']
    source_chunk = student_trace['captured_predicted_chunks'][list(student_trace['captured_replan_steps']).index(first_step)]
    first_teacher_chunk = labels[0]
    report = {'status': 'QUALIFIED_ONE_KNOWN_RECOVERY', 'source_cell': cell,
        'source_audit_sha256': common.sha256_file(OUT / 'N26_RAW_AUDIT.json'),
        'teacher_success': teacher['success'], 'student_success': student['success'],
        'teacher_terminal_step': teacher['steps'], 'contexts': len(samples), 'executed_lanes': 295,
        'mask_shape': [50, 6, 2], 'last_valid_lanes': samples[-1]['valid_lanes'],
        'context_yaw_range_deg': [min(s['yaw_error_deg'] for s in samples), max(s['yaw_error_deg'] for s in samples)],
        'first_paired_student_teacher_raw_mae': float(np.abs(source_chunk - first_teacher_chunk).mean()),
        'first_paired_student_teacher_raw_max_error': float(np.abs(source_chunk - first_teacher_chunk).max()),
        'samples': samples, 'new_teacher_action_queries': 0, 'training_updates': 0,
        'excluded': 'All failed continuations, uncommitted episodes, and unsampled terminal lanes; no padding is supervised.',
        'scope': 'Development supervision from one successful genuine-RGB angular recovery; not N26 completion, fresh data, causal coverage proof, or independent confirmation.'}
    common.atomic_npz(OUT / 'ANGULAR_EXECUTED_LABELS.npz', labels=np.asarray(labels), masks=np.asarray(masks))
    report['labels_file_sha256'] = common.sha256_file(OUT / 'ANGULAR_EXECUTED_LABELS.npz')
    common.write_json(OUT / 'ANGULAR_LEARNING_SUPPORT.json', report)
    print({k: report[k] for k in ('status', 'contexts', 'executed_lanes', 'last_valid_lanes', 'context_yaw_range_deg', 'first_paired_student_teacher_raw_mae')})


if __name__ == '__main__':
    main()
