"""Export the complete approved192 pool after every new raw audit; no native calls."""
from pathlib import Path
from collections import Counter
import shutil
import tarfile
import time
import numpy as np
from research.pusht_pool_a160_20261021_v1.common import read, write, sha, require, guard
from .admission import selection
from research.pusht_round2_20261020_v1.export_dataset import packet


def export_pool(c, records, audits, archives, output, deadline):
    selected = selection(records, audits, c)
    require(selected is not None, 'Need48 independently admitted episodes percondition')
    require(not set(selected['large_roots']) & set(c['holdout_roots']), 'Holdout leakage')
    output = Path(output)
    output.mkdir(exist_ok=False)
    assets, episodes, qs, actions_for_stats = [], [], [], []
    total_bytes = 0
    byroot = {r['root']: r for r in records}
    def asset(path):
        assets.append(dict(relative_path=path.relative_to(output).as_posix(),
                           size_bytes=path.stat().st_size, sha256=sha(path)))
    for root in selected['large_roots']:
        guard(deadline, output)
        row = byroot[root]
        dest = output/'episodes'/str(root)
        dest.mkdir(parents=True)
        with tarfile.open(archives[str(root)]['local']) as tf:
            trace = packet(tf, row['stem']+'_trajectory')
            act = np.asarray(trace['actions'], np.float32)
            q = np.asarray([s['joint_state'] for s in trace['states']], np.float32)
            times = np.asarray([s['time'] for s in trace['states']], np.float64)
            n = len(act)
            require(act.shape == (n, 2) and q.shape == (n+1, 5) and times.shape == (n+1,),
                    'ActualN actions/N+1observations differ')
            require(n > 0 and np.isfinite(act).all() and np.isfinite(q).all(), 'Finite train arrays')
            reserve = (n+1)*2*224*224*3+act.nbytes+q.nbytes+times.nbytes+16384
            require(total_bytes+reserve <= c['max_export_array_bytes'], 'Frozen32GiB output cap')
            guard(deadline, output, reserve+c['disk_floor_bytes'])
            images = {camera: np.lib.format.open_memmap(dest/(camera+'.npy'), mode='w+',
                dtype=np.uint8, shape=(n+1, 224, 224, 3)) for camera in ('cam_top', 'cam_side')}
            for index in range(n+1):
                if index % 32 == 0:
                    guard(deadline, output)
                frame = packet(tf, row['stem']+'_initial' if index == 0 else
                               'steps/'+row['stem']+'_'+str(index).zfill(4))
                require(np.array_equal(frame['state']['joint_state'], trace['states'][index]['joint_state']),
                        'Frame/state anchor differs')
                for camera in images:
                    image = frame['pixels'][camera]
                    require(image.shape == (224, 224, 3) and image.dtype == np.uint8, 'Actual RGB differs')
                    images[camera][index] = image
            for image in images.values():
                image.flush()
            del images
        for name, data in (('joint_state', q), ('action_xy', act), ('time', times)):
            np.save(dest/(name+'.npy'), data, allow_pickle=False)
        write(dest/'SOURCE_RECEIPT.json', dict(row=row, raw_audit=audits[str(root)],
            original_archive=archives[str(root)], pool_contract=c['contract_id']))
        for path in sorted(dest.iterdir()):
            asset(path)
        episodes.append(dict(id=str(root), root=root, condition=row['condition'], source='simulation_expert',
            source_contract=row['source_contract'], pool_contract=c['contract_id'], split='train',
            provenance_asset=(dest/'SOURCE_RECEIPT.json').relative_to(output).as_posix(),
            stratum=row.get('stratum','prospective_extension32'),
            label_qualified=True, steps=n, initial_fingerprint=row['initial_fingerprint'],
            arrays={name: (dest/(name+'.npy')).relative_to(output).as_posix()
                    for name in ('cam_top', 'cam_side', 'joint_state', 'action_xy')},
            timestamps=(dest/'time.npy').relative_to(output).as_posix()))
        if root in selected['small_roots']:
            qs.append(q[:-1].astype(np.float64))
            actions_for_stats.append(act.astype(np.float64))
        total_bytes += reserve
        print('EXPORT '+str(len(episodes))+'/96 root='+str(root), flush=True)
    stats = {}
    for name, parts in (('state', qs), ('action', actions_for_stats)):
        values = np.concatenate(parts)
        stats[name] = dict(mean=values.mean(0).tolist(), std=np.maximum(values.std(0), 1e-6).tolist(),
                           count=len(values), source='base24executedunpaddingtrainrows_terminalexcluded')
    stats['images'] = dict(mean=[.485, .456, .406], std=[.229, .224, .225], source='FixedImageNet')
    for name, data in (('SELECTION_24_96.json', selected), ('BASE24_STATS.json', dict(fit_roots=selected['small_roots'], stats=stats)),
                       ('EPISODES.json', episodes), ('ATTEMPT_MANIFEST.json', dict(registered=192, units=records)),
                       ('DATA_QUALITY_REPORT.json', dict(status='SEALED_WITH_MISSING', contract_id=c['contract_id'],
                        registered=192, outcomes=dict(Counter(r['status'] for r in records)),
                        selected=96, base=24, retrospective_stratum_disclosed=True,
                        formal_updates=0, source_contracts=sorted({r['source_contract'] for r in episodes})))):
        write(output/name, data)
        asset(output/name)
    manifest = dict(schema='pusht-amended192-audited-arrays-v1', status='DATA_ADMITTED_CONDITIONAL',
                    contract_id=c['contract_id'], assets=assets, historical_outcomes_known_before_amendment=True)
    write(output/'DATASET_DIGEST.json', manifest)
    return manifest
