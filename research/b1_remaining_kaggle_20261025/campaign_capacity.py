"""Read-only, per-unit local capacity estimate for the original B1 batch route.

Call before creating the next unit directory. This does not reserve disk space,
change STOP/controller state, delete artifacts, or contact a provider. The caller
must return without preparation/submission when next_unit_admissible is false.
"""
from pathlib import Path
import shutil
from research.pusht_formal_act_20261024.portable_unit.manifest import read, sha

HEADROOM_BYTES = 1 << 30
METADATA_SLACK_BYTES = 64 << 20
ACCEPTED = 'KAGGLE_SEGMENT_FULL_STATE_ACCEPTED_NOT_CAMPAIGN_ADMISSION'


def _positive(value):
    return type(value) is int and value > 0


def _reference(export, archive=None):
    export = Path(export)
    receipt = read(export / 'B1_PREDECESSOR_ACCEPTANCE.json')
    capsule = export / 'state.pt'
    if (receipt.get('status') != ACCEPTED or receipt.get('provider_artifact_verified') is not True
            or not _positive(receipt.get('capsule_bytes'))
            or not capsule.is_file() or capsule.stat().st_size != receipt['capsule_bytes']
            or sha(capsule) != receipt.get('capsule_sha256')):
        raise ValueError('Known accepted capsule bytes required for capacity estimate')
    result = dict(capsule_bytes=receipt['capsule_bytes'], capsule=str(capsule.resolve()),
                  capsule_sha256=receipt['capsule_sha256'], unit=receipt['unit'])
    if archive is not None:
        archive = Path(archive)
        if (not _positive(receipt.get('archive_bytes')) or not archive.is_file()
                or archive.stat().st_size != receipt['archive_bytes']
                or sha(archive) != receipt.get('archive_sha256')):
            raise ValueError('Known accepted archive bytes required for capacity estimate')
        result.update(archive_bytes=receipt['archive_bytes'], archive=str(archive.resolve()),
                      archive_sha256=receipt['archive_sha256'])
    return result


def check(campaign, unit, *, reference_export, reference_archive,
          previous_export=None, headroom_bytes=HEADROOM_BYTES):
    """Measure actual free bytes and estimate the next original fixed-shape unit.

    Reference must be an accepted initial0 for initialization or an accepted
    training unit for training. Same architecture/recipe: changing validation
    history and journals fit in the explicit 64 MiB slack; this is not a bound
    for a different model or unlimited retries. Recheck every next unit.
    """
    campaign = Path(campaign)
    if not campaign.is_dir() or not _positive(headroom_bytes):
        raise ValueError('Existing campaign volume and positive explicit headroom required')
    fresh = unit.get('fresh_initialization')
    if (type(fresh) is not bool or unit.get('kind') !=
            ('INITIALIZE_VALIDATE_SAVE' if fresh else 'RESTORE_TRAIN_VALIDATE_SAVE')):
        raise ValueError('Known original B1 unit kind required')
    reference = _reference(reference_export, reference_archive)
    if reference['unit'].get('fresh_initialization') is not fresh:
        raise ValueError('Reference must match initial or trained-state storage shape')
    predecessor = None
    if fresh:
        if previous_export is not None:
            raise ValueError('Fresh unit must not inherit a predecessor')
    else:
        if previous_export is None:
            raise ValueError('Actual previous accepted export required')
        predecessor = _reference(previous_export)
        if predecessor['unit']['id'] != unit.get('restore_from'):
            raise ValueError('Capacity predecessor must match exact next unit')
    previous_bytes = predecessor['capsule_bytes'] if predecessor else 0
    # Four predecessor copies cover packet, downloaded candidate (the canonical
    # readback is its hardlink), optional ZIP, and staging/one retained failure.
    # Two tar copies cover normal download plus one retained recovery download.
    # State export uses one physical copy: temporary export becomes a hardlink.
    components = dict(predecessor_copies=4 * previous_bytes,
                      output_archives=2 * reference['archive_bytes'],
                      output_capsule=reference['capsule_bytes'],
                      metadata_slack=METADATA_SLACK_BYTES)
    reserve = sum(components.values())
    free = shutil.disk_usage(campaign).free
    if type(free) is not int or free < 0:
        raise ValueError('Actual nonnegative free-space measurement required')
    floor = headroom_bytes + reserve
    admissible = free >= floor
    return dict(status='LOCAL_CAPACITY_READY' if admissible else 'LOCAL_CAPACITY_WAIT_NO_SUBMISSION',
                next_unit_admissible=admissible, unit_id=unit['id'],
                measured_free_bytes=free, headroom_bytes=headroom_bytes,
                next_unit_reserve_bytes=reserve, required_free_bytes=floor,
                shortfall_bytes=max(0, floor-free), components=components,
                reference=reference, predecessor=predecessor,
                retained_growth_estimate_bytes=(3 * previous_bytes + reference['archive_bytes']
                                               + reference['capsule_bytes'] + METADATA_SLACK_BYTES),
                estimate_scope='Fixed B1 shape; one retained recovery; no unlimited retry guarantee',
                controller_mutated=False, provider_mutated=False, automatic_cleanup=False)
