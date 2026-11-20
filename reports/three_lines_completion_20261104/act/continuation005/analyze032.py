"""Recompute ACT032 pose and cost evidence from the accepted terminal originals."""
import json
import math
from hashlib import sha256
from pathlib import Path

from build032 import H, read, row


def main():
    acceptance_path = H / 'ACCEPTANCE032.json'
    acceptance = read(acceptance_path)
    assert acceptance['status'] == 'ROOT_ACT032_EXACT_TERMINAL_NATIVE_EPISODES_VERIFIED'
    assert acceptance['remote_terminal_verified']
    output = Path(acceptance['collection']['path']).parent
    source = Path(acceptance['source_output_root'])
    assert source.resolve().is_relative_to(output.resolve())
    collection_path = output / 'ROOT_COLLECTION.json'
    assert row(collection_path) == {k: acceptance['collection'][k] for k in ('bytes', 'sha256')}

    previous = read(H / 'SCIENCE031.json')
    completed = acceptance['completed_units']
    assert completed == previous['global_next_four'][:len(completed)]
    assert len(completed) == len(acceptance['native_commits'])
    episodes = source / 'formal_work/evaluation/episodes'
    results = []
    for unit, commit in zip(completed, acceptance['native_commits'], strict=True):
        unit_key = sha256(json.dumps(unit, sort_keys=True, allow_nan=False).encode()).hexdigest()
        folder = episodes / unit_key
        assert commit['unit'] == unit
        paths = [folder / name for name in ('RESULT.json', 'TRAJECTORY.json')]
        for path in paths:
            proof = row(path)
            assert proof == acceptance['raw_files'][path.relative_to(output).as_posix()]
            assert proof['sha256'] == commit['files'][path.name]
        result, trajectory = map(read, paths)
        assert result['id'] == unit
        states = trajectory['states']
        assert len(states) == result['steps'] + 1 and len(trajectory['actions']) == result['steps']
        for state in states:
            delta = state['block_yaw'] - state['target_yaw']
            yaw = abs(math.degrees(math.atan2(math.sin(delta), math.cos(delta))))
            assert math.isclose(state['dxy'], math.dist(state['block_xy'], state['target_xy']), abs_tol=1e-12)
            assert math.isclose(state['yaw_error_deg'], yaw, abs_tol=1e-10)
        first_joint_hit = next((i for i, state in enumerate(states)
                                if state['dxy'] <= .015 and state['yaw_error_deg'] <= 5), None)
        assert result['success'] == (first_joint_hit is not None)
        minimum = min(states, key=lambda s: s['dxy'])
        results.append(dict(id=unit, success=result['success'], outcome=result['outcome'],
                            controls=result['steps'], queries=result['counters']['query_entered'],
                            min_dxy_mm=1000 * minimum['dxy'], yaw_at_min_dxy_deg=minimum['yaw_error_deg'],
                            final_dxy_mm=1000 * states[-1]['dxy'], final_yaw_deg=states[-1]['yaw_error_deg'],
                            position_ever=minimum['dxy'] <= .015,
                            orientation_ever=any(s['yaw_error_deg'] <= 5 for s in states),
                            first_joint_hit=first_joint_hit))

    partition = acceptance['formal_partition_after']
    costs = acceptance['costs_new']
    assert partition['accepted'] == previous['cumulative_accepted'] + len(results)
    assert partition['unknown_no_replay'] == previous['unknown_no_replay']
    assert sum(r['controls'] for r in results) == costs['controls']
    assert sum(r['queries'] for r in results) == costs['neural_queries']
    assert costs['physics_steps'] == 50 * costs['controls']
    new_success = sum(r['success'] for r in results)
    record = dict(status='ACT032_ACCEPTED_TRACE_REHASH_PASS', acceptance=row(acceptance_path),
                  new_results=results, new_success=new_success,
                  cumulative_success=previous['cumulative_success'] + new_success,
                  partition=partition, costs_new=costs, provider_mutations=0, scientific_calls=0)
    with (H / 'SCIENCE032.json').open('x', encoding='utf8', newline='\n') as f:
        json.dump(record, f, indent=2)
        f.write('\n')
    print(json.dumps(record, indent=2))


if __name__ == '__main__':
    main()
