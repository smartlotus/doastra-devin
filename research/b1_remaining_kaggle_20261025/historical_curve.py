"""Locate one pinned historical B1 state without querying or mutating providers."""
from pathlib import Path
import json
import tarfile
from datetime import datetime, timezone
from research.pusht_formal_act_20261024.portable_unit.manifest import read, sha

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/b1_remaining_kaggle_20261025/HISTORICAL_DOSE30_CURVE_001'
SCOPES=[
 '.runtime/b1_confirmed_bootstrap_20261024/private_run001',
 '.runtime/b1_formal30_20261024/private_run001',
 '.runtime/b1_remaining_20261024/integration003/package/evidence/predecessor',
 '.runtime/b1_remaining_20261024/private_successor004',
 '.runtime/b1_offline_compare_20261024/inputs001',
 '.runtime/b1_range_successor_20261024',
 '.runtime/kaggle_adapter_20261024/b1_restored001/inputs',
]


def main():
    prefix_path=ROOT/'reports/b1_remaining_kaggle_20261025/COMPLETED_PREFIX_001.json'
    prefix=read(prefix_path);sources=prefix['evidence']
    for key in ('first_acceptance','first_archive'):
        assert sha(ROOT/sources[key]['path'])==sources[key]['sha256']
    with tarfile.open(ROOT/sources['first_archive']['path']) as t:
        training=json.load(t.extractfile('TRAINING_RESULT.json'))
        exported=json.load(t.extractfile('first_inference.EXPORT.json'))
        members=[m.name for m in t]
    proof=training['provider']
    assert proof==exported['provider_checkpoint']==prefix['first_proof']['checkpoint_provider']
    assert exported['model']==dict(id='dose30_seed886101',dose=30,seed=886101)
    wanted={proof['bytes']:proof['sha256'],proof['checkpoint_bytes']:proof['checkpoint_sha256'],
            exported['bytes']:exported['sha256']}
    matches=[];candidates=[];inventories=[]
    for relative in SCOPES:
        folder=ROOT/relative;count=0
        if folder.exists():
            for p in folder.rglob('*'):
                if not p.is_file() or p.is_symlink():continue
                count+=1
                if p.suffix not in ('.pt','.tar','.gz','.bin','.part'):continue
                size=p.stat().st_size
                if size not in wanted:continue
                record=dict(path=str(p),bytes=size,sha256=sha(p));candidates.append(record)
                if record['sha256']==wanted[size]:matches.append(record)
        inventories.append(dict(path=str(folder),exists=folder.exists(),files_examined_metadata_only=count))
    # Snapshot files are sparse status events, not complete training histories.
    obsroot=ROOT/SCOPES[0];observations=list(obsroot.glob('OBS_*_STATE.json'))
    with_history=[]
    def contains_history(value):
        if isinstance(value,dict):return 'validation_history' in value or any(contains_history(v) for v in value.values())
        if isinstance(value,list):return any(contains_history(v) for v in value)
        return False
    for p in observations:
        if contains_history(read(p)):with_history.append(str(p))
    assert not matches, 'Trusted local artifact located: inspect it before issuing a download proposal'
    assert not with_history, 'Historical history found in observations: consume it'
    source=ROOT/'.runtime/b1_confirmed_bootstrap_20261024/source001/package/cubeplace_unit/worker.py'
    persistence=ROOT/'research/b1_formal30_20261024/persistence.py'
    result=dict(status='PINNED_FULL_STATE_REMOTE_LOCAL_CURVE_NOT_FOUND',observed_utc=datetime.now(timezone.utc).isoformat(),
        model=exported['model'],validation_history=None,requested_steps=[0,1000],
        evidence_chain=dict(prefix=dict(path=str(prefix_path),sha256=sha(prefix_path)),
          acceptance=sources['first_acceptance'],archive=sources['first_archive'],
          archive_members_used=['TRAINING_RESULT.json','first_inference.EXPORT.json'],
          provider_matches_original_export_and_prefix=True),
        full_state_provider=proof,
        local_search=dict(scope='Only indexed model-delivery and related restoration folders within the project; not whole-disk or all-run search',
          folders=inventories,exact_size_candidates=candidates,verified_matches=matches,
          pinned_student_archive_has_training_model_RESULT=False,pinned_student_archive_has_checkpoint=False,
          original_status_snapshots_checked=len(observations),snapshot_history_matches=with_history),
        storage_semantics=dict(worker_source=str(source),worker_sha256=sha(source),
          validation_history_saved_in_full_checkpoint="value['validation_history']=history before common_state.save",
          persistence_source=str(persistence),persistence_sha256=sha(persistence),
          archive_members=['g_010000_ffcf6bd930c34196af1f8262295837da.pt','FINAL_COMMITTED.json','RUN.json']),
        minimal_readonly_download_proposal=dict(file_id=proof['file_id'],parent_id=proof['parent_id'],
          download_requests=1,expected_bytes=proof['bytes'],expected_sha256=proof['sha256'],
          destination=str(ROOT/'.runtime/b1_remaining_kaggle_20261025/historical_dose30_curve001/provider.tar'),
          network_scope='Download exactly this existing Drive object with original authenticated Store.verify_bytes or supported Drive file download; no upload, list-all, allocation, or training replay',
          disk_addition_bytes=proof['bytes'],extraction_required=False,
          validation_steps=[
            'Create a new recovery directory; preserve a partial download and use bounded supported retry only.',
            'Require exact archive byte count and SHA256 before any pickle load.',
            'Read tar members without filesystem extraction; require three regular unique members and the exact checkpoint object basename.',
            'Check FINAL_COMMITTED.json SHA256='+proof['local_receipt_sha256']+' and RUN.json SHA256='+proof['run_manifest_sha256']+'.',
            'Check checkpoint member bytes='+str(proof['checkpoint_bytes'])+' and SHA256='+proof['checkpoint_sha256']+'.',
            'Only after all identity checks, CPU torch.load(map_location=cpu) trusted checkpoint; inspect identity,step,stats,recipe,validation_history. No model construction, optimizer.step, GPU or native environment.',
            'Require identity='+proof['identity']+', step10000, complete original history steps0,1000,...10000, finite values. Return all11 points, then compare the requested0/1000 against the accepted seed886102 prefix.'
          ]),
        no_provider_access_performed=True,no_live_run_access_or_mutation=True,
        limitation='Stable file ID and historical full-byte verification identify the target; current remote availability is not yet reverified. No historical values are inferred.')
    OUT.with_suffix('.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    md=f'''# Historical dose30 curve: exact recovery target

The same-dose seed886101 step0/1000 validation values remain unavailable locally. This audit resolves the recovery target, not the values: the original accepted full-state checkpoint is one immutable Drive object.

| Field | Original verified value |
|---|---|
| Model | dose30_seed886101 |
| Drive file ID | `{proof['file_id']}` |
| Parent folder ID | `{proof['parent_id']}` |
| Full archive bytes | {proof['bytes']} |
| Archive SHA256 | `{proof['sha256']}` |
| Checkpoint member bytes | {proof['checkpoint_bytes']} |
| Checkpoint SHA256 | `{proof['checkpoint_sha256']}` |
| Original final step | {proof['step']} |

The original `TRAINING_RESULT.json` and `first_inference.EXPORT.json` in the SHA-pinned STUDENT_RESULT.tar agree exactly with COMPLETED_PREFIX_001's full-state provider proof. Original worker source saves `validation_history` into its complete checkpoint before publication. The publication code packages the checkpoint, FINAL_COMMITTED.json and RUN.json. Consequently one download should recover the entire historical curve, including steps0 and1000, without replaying training or loading a policy for inference.

The search examined metadata only within seven specific delivery/restoration folders, checked exact-size archive/checkpoint candidates against the pinned hashes, and inspected {len(observations)} original sparse status snapshots for a history field. No matching local full-state or inference archive was found in those indexed locations; the status snapshots contain no validation_history. The available student delivery archive contains completion/native evidence, not model RESULT.json or a checkpoint. This is a scoped negative result, not a claim that no other copy exists anywhere.

Root's minimal next action is a single authenticated read of the file ID above into a new `.runtime/b1_remaining_kaggle_20261025/historical_dose30_curve001/provider.tar` (about140.66MiB added disk). Verify archive bytes/SHA, inspect the three tar members without extraction, verify checkpoint and receipt/RUN hashes, then CPU-load only the trusted complete state to read its history. Exact receipt/RUN hashes and stepwise checks are in the companion JSON. No provider mutation, new allocation, credential change, optimizer update, native episode, plan change or replay is required.

Current remote availability has not been queried by this task. Both requested validation values remain null until original bytes are recovered; dose120 is not substituted. The active B1 unit was not inspected or changed.

Reproduce this locator with `python -B -m research.b1_remaining_kaggle_20261025.historical_curve`. It performs local read-only evidence checks and writes only these two reports.
'''
    OUT.with_suffix('.md').write_text(md,encoding='utf-8')
    print(json.dumps(dict(status=result['status'],file_id=proof['file_id'],bytes=proof['bytes'],snapshots=len(observations),scoped_files=sum(x['files_examined_metadata_only'] for x in inventories))))


if __name__=='__main__':main()
