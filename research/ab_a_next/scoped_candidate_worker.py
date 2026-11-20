"""Collect pinned native reset states without a renderer, policy, or outcome."""

import json
from pathlib import Path
import sys
import time

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from native_reset_worker import require, run, state_digest, state_values


POOL_SIZE = 320
RECENT_WITNESS_COUNT = 9


def limits(size):
    return dict(compile_model=1, MjData=1, mj_name2id=2, mj_resetDataKeyframe=size, mj_forward=size)


def collect(env, table, np, ledger):
    rows = table['rows']
    for item in rows:
        require(time.monotonic() < ledger.deadline and not any((root/'STOP').exists()
                for root in (ledger.work, Path('/kaggle/working'))), 'Reset screening stopped before next row')
        seed = item['reset_seed']
        ledger.value.update(stage='candidate_reset', current_seed=seed)
        ledger.value['original_reset_attempted'] += 1
        ledger.flush()
        _, info = env.reset(seed=seed)
        ledger.value['original_reset_completed'] += 1
        values = state_values(env, np)
        require(info == {} and values['time'].item() == 76.026 and values['wrapper_step'].item() == 0
                and all(np.isfinite(value).all() for value in values.values()), 'Actual reset boundary differs')
        digest = state_digest(values, np)
        ledger.rows.append(dict(item, configuration_matches=True, native_vector_sha256=digest,
                                native_fields={name: value.tolist() for name, value in values.items()}))
        ledger.flush(records=True)
    counts = {name: dict(attempted=cap, completed=cap) for name, cap in limits(len(rows)).items()}
    require(ledger.value['method_counts'] == counts, 'Exact completed candidate reset counts differ')
    ledger.value.update(status='SCOPED_RESET_STATES_MATERIALIZED', stage='complete', current_seed=None,
                        count=len(rows), attempted_incomplete_calls=0)
    ledger.flush(records=True)
    return ledger.value.copy()


def main():
    site, witness, table, scene, work, deadline, library = sys.argv[1:]
    table = json.loads(Path(table).read_bytes())
    rows = table['rows']
    require(len(rows) == POOL_SIZE + RECENT_WITNESS_COUNT
            and len({row['reset_seed'] for row in rows}) == len(rows)
            and all(type(row['reset_seed']) is int and 0 <= row['reset_seed'] < 2**32 for row in rows)
            and all(row['role'] == 'RECENT_B_WITNESS' for row in rows[:RECENT_WITNESS_COUNT])
            and all(row['role'] == 'OUTCOME_FREE_CANDIDATE' for row in rows[RECENT_WITNESS_COUNT:]),
            'Explicit ordered recent references and candidate pool required')
    result = run(site, json.loads(Path(witness).read_bytes()), table, scene, work, float(deadline), library,
                 evaluate=collect, method_caps=limits(len(rows)))
    from native_reset_worker import publish
    publish(Path(work)/'NATIVE_RESET_AUDIT.json', result)


if __name__ == '__main__':
    main()
