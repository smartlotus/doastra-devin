"""Reconstruct the original ACT ledger and check the next exact prefix on CPU."""

import copy
import json
from pathlib import Path
import shutil
import sys
import time

from assemble_history import proof, without_path


def verify_frontier(target, scratch, frozen, *, inherited_count, legacy_count, unknown):
    import batch
    import entry
    import frontier
    import native

    payload = json.loads((target / 'PAYLOAD.json').read_bytes())
    boot_root = scratch / 'boot'
    entry.unpack(target / 'SOURCE_PACKET.tar.bin', boot_root)
    for relative, expected in payload['source_overlay'].items():
        source = target / expected['filename']
        assert proof(source) == without_path(expected)
        dest = boot_root / relative
        assert dest.resolve().is_relative_to(boot_root.resolve())
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
    plan = json.loads((boot_root / 'DEPLOYMENT003.json').read_bytes())
    runtime_payload = dict(payload, input=str(target), started_wall=time.time())
    boot = scratch / 'BOOT_ID'
    boot.write_text('ACT_EXACT_CPU_FIXTURE\n', encoding='utf8')
    sys.path.insert(1, str(boot_root))
    try:
        from research.act_continuation_20261027.recovery351 import adapter
        from research.act_continuation_20261027.recovery351 import evidence as original

        scope, evidence, selected = batch.scope_and_units(boot_root, runtime_payload, boot_file=boot)
        assert selected == frozen['selected'] and original.UNKNOWN == unknown
        verified, costs, _ = frontier.load(target, payload['frontier'], payload['frontier_acceptance'],
                                            evidence.value['contract'], original.ELIGIBLE,
                                            payload['source_packet']['sha256'], plan['source'])
        assert len(verified) == frozen['partition_before']['accepted'] - inherited_count
        assert costs == scope['formal_batch']['prior_spent']
        test_scope = dict(
            status='FROZEN_RECOVERY351', cpu_only=True,
            authorization_ref='CPU_TEST_FIXTURE_NOT_EXPERIMENT_AUTHORIZATION',
            continuation_id='act384-suffix-cpu-test351', inheritance=evidence.ref,
            original_contract_sha256=original.digest(evidence.value['contract']),
            original_decision_sha256=original.digest(evidence.value['decision']),
            unknown=list(original.UNKNOWN), eligible=list(original.ELIGIBLE), denominator=384,
            historical_costs=copy.deepcopy(evidence.value['historical_costs']),
            qualification=dict(policy='NEW_DEPLOYMENT_FOUR_QUERY_ORIGINAL_FIXTURE',
                               already_spent_queries=12, new_query_cap=4, native_fixture_seconds=180),
            budget=scope['budget'], old_run_reopened=False, confirmatory_statistics_allowed=False,
            native_persistence_revision=scope['native_persistence_revision'],
        )
        ledger_root = boot_root / 'ledger'
        frontier.install(ledger_root, verified)
        native.install_preload()
        ledger, _ = adapter.preload(boot_root, test_scope, ledger_root)
        summary = ledger.summary()['counts']
        assert summary['NOT_RUN'] == frozen['partition_before']['known_unexecuted']
        assert summary['UNKNOWN_OPEN_NO_REPLAY'] == len(unknown) and ledger.next_unit()['id'] == selected[0]
        units = list(ledger.native_units)
        assert len(units) == len(verified) - legacy_count
        rejected = []
        for unit in [units[0], units[-1], *unknown]:
            try:
                ledger.open(unit)
            except (ValueError, AssertionError):
                rejected.append(unit)
            else:
                raise AssertionError('Historical unit admitted for replay')
    finally:
        sys.path.remove(str(boot_root))
    return dict(selected=selected, partition_before=frozen['partition_before'],
                replay_rejections=rejected, native_commits=len(units), prior_frontier_costs=costs,
                reconstructed_files=sum(path.is_file() for path in target.rglob('*')))
