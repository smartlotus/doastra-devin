"""Metadata-only historical plan protocol exercise, never a new rollout.

Place cloud_journal_audit.py and sequence_protocol.py on the same import path.
Full archive/member hashing reads bytes, but never deserializes NPZ/checkpoints.
"""
import hashlib
import json
from pathlib import Path
import time

from cloud_journal_audit import read_archive
import sequence_protocol


RUN_ID = 'ab_a_a04_pair_20261111_002'
CONTRACT = 'ad535940bd6c10a25af87bf4291f2705395d31038bac66d5f48ce779fc6bc637'
ARCHIVE_SHA256 = 'b7655b48225894ad0447d84571207cca5a6cd53c4e6702058344225c5d43081a'
ARCHIVE_BYTES = 225560270


def require(value, message):
    if not value:
        raise ValueError(message)


def check(path, entry, deadline, module=sequence_protocol):
    """Return <128KiB compact synthetic compatibility evidence; write nothing."""
    require(entry['run_id'] == RUN_ID and entry['contract'] == CONTRACT, 'Wrong historical run/contract')
    require(entry['uploaded']['sha256'] == ARCHIVE_SHA256 and entry['uploaded']['bytes'] == ARCHIVE_BYTES
            and len(entry['files']) == 171, 'Wrong accepted archive identity')
    slots = entry['expected_slots']
    require(len(slots) == 32 and len({s['cut_id'] for s in slots}) == 32
            and [s['order'] for s in slots] == list(range(32)), 'Expected32 unique ordered frozen slots')
    bodies = read_archive(Path(path), entry, deadline)
    indexed = {row['name']: row for row in entry['files']}

    def metadata(name):
        require(time.monotonic() < deadline, 'Protocol check deadline reached')
        body, proof = bodies[name], indexed[name]
        require(len(body) == proof['bytes'] and hashlib.sha256(body).hexdigest() == proof['sha256'], 'Metadata member hash differs')
        return json.loads(body)

    result, labels = metadata('AB_A_PAIR_RESULT.json'), metadata('PAIR_LABELS.json')
    require(result['run_id'] == labels['run_id'] == RUN_ID and result['binding'] == labels['binding'] == CONTRACT,
            'Historical metadata run/binding differs')
    require(result['pair_labels'] == labels, 'Result/PAIR_LABELS differs')
    rows, fields = labels['rows'], labels['feature_fields']
    require(len(rows) == 32 and [row['slot'] for row in rows] == slots, 'Frozen slot identity/order differs')
    require(len(fields) == len(set(fields)), 'Duplicate feature fields')
    output, materialized = [], 0
    for row in rows:
        require(time.monotonic() < deadline, 'Protocol check deadline reached')
        slot = row['slot']
        item = dict(cut_id=slot['cut_id'], root_id=slot['root_id'], head=slot['head'], control=slot['control'],
                    order=slot['order'], missing_reasons=row['missing_reasons'])
        member = f"CUT_{slot['cut_id']}.json"
        if row['cut_identity'] is None:
            require(row['features'] is None and row['label'] is None and
                    'CAPTURE_ORIGINAL_NATIVE_FULL_SUCCESS' in row['missing_reasons'] and member not in indexed,
                    'Missing-cut metadata differs')
            require(f"CUT_{slot['cut_id']}.npz" not in indexed, 'Unavailable cut unexpectedly has native member')
            item.update(status='HISTORICAL_PARENT_SUCCESS_CUT_UNAVAILABLE', schedules=[])
            output.append(item)
            continue
        meta = metadata(member)
        cut = row['cut_identity']
        require(meta['cut_identity'] == cut and cut['slot'] == slot and meta['features'] == row['features'], 'Cut metadata identity differs')
        require(indexed[f"CUT_{slot['cut_id']}.npz"]['sha256'] == cut['native_sha256'], 'Native member pointer hash differs')
        require(module.identity(meta['queue']) == cut['queue_sha256'] and module.identity(meta['rng']) == cut['rng_sha256'],
                'Queue or post-query RNG identity differs')
        require(len(row['features']) == len(fields), 'Feature field count differs')
        features = dict(zip(fields, row['features']))
        previous = (features['previous_action.x_m'], features['previous_action.y_m'])
        # Converting immutable JSON copies preserves native plan IDs and lane order.
        def plan(key):
            value = dict(meta['queue'][key])
            require(set(value) == {'plan_id','source_id','queried_at','available_at','actions'}, 'Plan fields differ')
            value['actions'] = tuple(tuple(action) for action in value['actions'])
            return module.Plan(**value)
        old, new = plan('old'), plan('new')
        source = slot['source_id']
        require(source == f"fte{slot['head']}", 'Head/source identity differs')
        item.update(status='SYNTHETIC_SCHEDULE_CONSTRUCTED_NOT_ROLLOUT', cut_member=member,
                    cut_member_sha256=indexed[member]['sha256'], rng_identity=cut['rng_sha256'],
                    previous_target=previous, hold_status='CONDITIONAL_UNQUALIFIED', native_previous_action_allowed=False,
                    schedules=[])
        schedules = {}
        for arm in [module.COMPLETE_OLD_TAIL, module.COMPLETE_NEW_PREFIX, module.NEW_FIRST_ACTION_ONLY]:
            schedule = module.build_schedule(run_id=RUN_ID, expected_source_id=source, cut=slot['control'],
                old=old, new=new, arm=arm, shared_post_query_rng_sha256=cut['rng_sha256'])
            schedules[arm] = schedule
            cursor, committed, refusal = module.start(schedule), [], None
            for offset in range(6):
                require(time.monotonic() < deadline, 'Protocol check deadline reached')
                _, paused, status = module.next_step(schedule, cursor, stop_run_id=RUN_ID)
                require(status == 'PAUSED', 'Synthetic scopedSTOP failed')
                cursor = module.resume(schedule, module.restore_cursor(schedule, json.loads(json.dumps(paused.to_dict()))))
                selected, cursor, status = module.next_step(schedule, cursor)
                if status == 'ENVELOPE_REFUSAL':
                    refusal = offset
                    break
                require(status == 'READY' and selected.offset == offset and selected.control == slot['control']+offset,
                        'Synthetic selected offset/clock differs')
                require(module.query_due(schedule, selected.control) == (offset == 0), 'Query inside commitment')
                committed.append(selected.control)
                cursor = module.commit(schedule, cursor, selected)
            require(committed == list(range(slot['control'],slot['control']+len(committed))), 'Synthetic repeated/skipped commit')
            item['schedules'].append(dict(arm=arm,digest=schedule.digest,
                # Every candidate remains visible, even after an earlier refusal.
                lane_control_identity=[[e.control,e.origin,e.source_lane,e.queried_at] for e in schedule.entries],
                candidate_actions=[e.action for e in schedule.entries],
                first_candidate_refusal_offset=refusal,synthetic_committed_offsets=len(committed),cursor=cursor.to_dict()))
        reference = schedules[module.COMPLETE_OLD_TAIL]
        item.update(age=reference.old_age,remaining=reference.old_remaining,primary_eligible=reference.primary_eligible,
                    old_plan_id=old.plan_id,new_plan_id=new.plan_id,source_id=source,
                    new_equals_first_actions=schedules[module.COMPLETE_NEW_PREFIX].entries == schedules[module.NEW_FIRST_ACTION_ONLY].entries)
        require(reference.old_remaining != 1 or item['new_equals_first_actions'], 'm1 degeneracy differs')
        materialized += 1
        output.append(item)
    require(len(output) == 32 and materialized == 30, 'Historical materialized/missing denominator differs')
    report = dict(schema='ab-a-next-historical-protocol-check-v1',status='SYNTHETIC_METADATA_COMPATIBILITY_ONLY',
        source_run_id=RUN_ID,source_contract=CONTRACT,archive_sha256=entry['uploaded']['sha256'],
        planned_slots=32,materialized_cuts=30,parent_missing=2,rows=output,
        native_calls=0,model_loads=0,policy_queries=0,optimizer_updates=0,new_Y_labels=0,automatic_replay=False,
        native_integration_gaps=['No native state restore or control execution','No RGB/model-input reconstruction',
            'No real STOP/resume or RNG restoration','No native hold admission','No new full-prefix outcome or CODE_QUALIFIED'],
        interpretation='Old-tail plus fixed cached-new suffix is an explicit treatment protocol; no new success/failure outcome inferred')
    require(len(json.dumps(report,separators=(',',':'),allow_nan=False).encode()) < 128*1024, 'Compact report exceeds128KiB')
    return report
