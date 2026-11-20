"""Fixed CPU ridge diagnostic; never imports torch or changes a control policy."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
os.environ['OMP_NUM_THREADS'] = '2'
from pathlib import Path
from datetime import datetime, timezone
import argparse
import csv
import hashlib
import json
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/geometry_decodability_probe_20261018'
PLAN = ROOT / 'plans/20261018_geometry_decodability_probe/CONTRACT.json'
COORDS = ROOT / 'runs/relative_geometry_io_recovery_20261018'
WINDOWS = ROOT / 'plans/20261017_readout_pilot_preparation/FULL_CACHE_CONTRACT.json'
METHODS = ('coords_joint', 'joint_only', 'constant')


def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def write(p, obj):
    with p.open('x', encoding='utf8') as f:
        json.dump(obj, f, indent=2)
        f.write('\n')


def prepare():
    feasibility = ROOT / 'reports/g3_geometry_probe_feasibility_normalized_20261018/FEASIBILITY.json'
    assert read(feasibility)['status'] == 'ASSETS_FEASIBLE_FOR_SEPARATE_FIXED_PROBE'
    inherited = read(ROOT / 'plans/20261018_g3_geometry_probe_feasibility_normalized/CONTRACT.json')['source_sha256']
    files = dict(inherited)
    for p in (Path(__file__), feasibility, ROOT / 'webhelp/chatgpt_review/c034_g3_completed_decision_20261018_v1/LOCAL_REVIEW.md'):
        files[p.relative_to(ROOT).as_posix()] = sha(p)
    PLAN.parent.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    write(PLAN, dict(authority='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016; user long-goal direction4; Astra fixed probe ruling 18October2026',
        question='Do original frozen coordinates add low-capacity same-time geometry decodability beyond joint history on all four validation demonstrations?',
        scope='Direction4 information diagnostic, not further direction1 attribution or control effectiveness.',
        sources=[6101,6102], original_split=dict(train_trajectories=24, validation_trajectories=4, train_windows=945, validation_windows=223),
        features=dict(coords_joint=266, joint_only=10, coordinate_shape=[4,32,2], history='max(0,anchor-1),anchor; both original cameras, no new geometric feature'),
        target='anchor same-time block-minus-target worldXY metres and sin/cos relative yaw radians, from original saved truth only',
        fit=dict(algorithm='float64 ridge linear multi-output, unpenalized intercept, no matrix inverse',
                 objective='mean_n squared standardized-target Frobenius residual + .01*sum(B**2)',
                 penalty=.01, standardization='train-only column mean and population std; std<1e-8 becomes1; targets same rule',
                 samples='945windows equally weighted, no validation tuning', max_fits=4),
        metrics=dict(primary='equal-trajectory mean XY vectorL2mm and absolute wrapped yawdeg',
                     secondary='window-weighted means; all24train and4validation per-trajectory scores',
                     degenerate='predicted sincos norm<1e-8: score180degrees, count separately, no dropping'),
        screen='POSITIVE_INCREMENTAL_GEOMETRY_SIGNAL only if bothsources val primary XY AND yaw strictly beat bothjoint/constant, AND each metric improves vsjoint on>=3of4trajectories per source; otherwise MIXED_OR_NOT_DETECTED. This is a prespecified descriptive screen, not statistical confirmation or practical-value proof.',
        decision='Both outcomes close this probe. Positive only supports designing a matched geometry-auxiliary intervention; mixed does not prove absent information. No policy training in this package; no lambda/architecture/seed search.',
        caps=dict(activity_s=120, derived_bytes=16*1024**2, fits=4, arithmetic_window_predictions=9344, cpu_threads=2,
                  policy_optimizer_updates=0, encoder_or_policy_forward=0, cuda=0, teacher=0, physics=0, render=0, new_roots=0),
        source_sha256=files))
    print(json.dumps(dict(prepared=True, input_files=len(files), contract_sha256=sha(PLAN))))


def labels(split):
    windows = read(WINDOWS)[f'{split}_windows']
    by_episode = {}
    for w in windows:
        if w['episode_id'] not in by_episode:
            with np.load(Path(w['folder']) / 'episode.npz', allow_pickle=False) as z:
                by_episode[w['episode_id']] = {k: z[k] for k in ('block_xy','target_xy','block_yaw','target_yaw')}
    ys = []
    for w in windows:
        a, z = w['anchor'], by_episode[w['episode_id']]
        # Use float64 arithmetic on the originally stored float32 pose.
        xy = z['block_xy'][a].astype(np.float64) - z['target_xy'][a].astype(np.float64)
        yaw = float(z['block_yaw'][a]) - float(z['target_yaw'][a])
        ys.append(np.r_[xy, np.sin(yaw), np.cos(yaw)])
    return np.asarray(ys), windows


def normalized(a):
    mu, scale = a.mean(0), a.std(0)
    scale = np.where(scale < 1e-8, 1., scale)
    return (a-mu)/scale, mu, scale


def fit_ridge(x, y):
    a, xmu, xscale = normalized(x)
    target, ymu, yscale = normalized(y)
    # Center explicitly; intercept remains unpenalized despite floating-point means.
    am, tm = a.mean(0), target.mean(0)
    a, target = a-am, target-tm
    matrix = a.T @ a / len(a) + .01*np.eye(a.shape[1])
    rhs = a.T @ target / len(a)
    weights = np.linalg.solve(matrix, rhs)
    intercept = tm-am @ weights
    residual = np.linalg.norm(matrix @ weights-rhs) / max(1., np.linalg.norm(rhs))
    assert residual < 1e-10 and np.isfinite(weights).all()
    return dict(weights=weights, intercept=intercept, xmean=xmu, xscale=xscale,
                ymean=ymu, yscale=yscale), float(residual)


def predict(x, params):
    return (((x-params['xmean'])/params['xscale']) @ params['weights']+params['intercept'])*params['yscale']+params['ymean']


def metrics(pred, target):
    xy = np.linalg.norm(pred[:,:2]-target[:,:2],axis=1)*1000
    degenerate = np.linalg.norm(pred[:,2:],axis=1) < 1e-8
    angle = np.arctan2(pred[:,2],pred[:,3])-np.arctan2(target[:,2],target[:,3])
    yaw = np.abs(np.degrees(np.arctan2(np.sin(angle),np.cos(angle))))
    yaw[degenerate] = 180.
    return dict(xy_mm=float(xy.mean()), yaw_deg=float(yaw.mean()), undefined_directions=int(degenerate.sum()))


def run():
    started = time.monotonic()
    c = read(PLAN)
    assert not (OUT/'RESULT.json').exists(), 'Do not repeat a completed diagnostic'
    for relative, expected in c['source_sha256'].items():
        assert sha(ROOT/relative) == expected, relative
    predictions, rows, aggregate, fit_residuals = 0, [], {}, {}
    data = {split: labels(split) for split in ('train','validation')}
    models = {}
    for source in (6101,6102):
        cached = {}
        for split in data:
            with np.load(COORDS/f'coordinates_{source}_{split}.npz',allow_pickle=False) as z:
                joints=z['states'].astype(np.float64).reshape(len(z['states']),10)
                coords=z['coords'].astype(np.float64).reshape(len(joints),256)
                cached[split]=dict(joint_only=joints, coords_joint=np.c_[coords,joints])
        for method in METHODS[:2]:
            params, normal_residual = fit_ridge(cached['train'][method],data['train'][0])
            models[source,method]=params
            fit_residuals[f'{source}_{method}']=normal_residual
            np.savez_compressed(OUT/f'fit_{source}_{method}.npz',**params)
        for split, (target,windows) in data.items():
            ids=np.array([w['episode_id'] for w in windows])
            pred=np.stack([predict(cached[split][method],models[source,method]) if method!='constant'
                           else np.broadcast_to(data['train'][0].mean(0),target.shape).copy() for method in METHODS],axis=1)
            assert pred.shape==(len(target),3,4) and np.isfinite(pred).all()
            predictions += len(target)*3
            np.savez_compressed(OUT/f'predictions_{source}_{split}.npz',predictions=pred,target=target,
                                episode_id=ids,anchor=np.array([w['anchor'] for w in windows]))
            for index,method in enumerate(METHODS):
                local=[]
                for episode in sorted(set(ids)):
                    mask=ids==episode
                    score=metrics(pred[mask,index],target[mask])
                    row=dict(source=source,split=split,method=method,episode_id=episode,windows=int(mask.sum()),**score)
                    rows.append(row)
                    local.append(row)
                aggregate[f'{source}_{split}_{method}']=dict(trajectories=len(local), windows=len(target),
                    equal_trajectory=dict(xy_mm=float(np.mean([r['xy_mm'] for r in local])),yaw_deg=float(np.mean([r['yaw_deg'] for r in local]))),
                    window_weighted=metrics(pred[:,index],target))
        assert time.monotonic()-started < 120
    # Recompute all reported metrics from persisted arrays, not fitted models.
    for source in (6101,6102):
        for split in data:
            with np.load(OUT/f'predictions_{source}_{split}.npz',allow_pickle=False) as z:
                for i,method in enumerate(METHODS):
                    for row in [r for r in rows if r['source']==source and r['split']==split and r['method']==method]:
                        mask=z['episode_id']==row['episode_id']
                        pred,target=z['predictions'][mask,i],z['target'][mask]
                        xy=np.sqrt(np.square(pred[:,:2]-target[:,:2]).sum(1))*1000
                        undefined=np.sqrt(np.square(pred[:,2:]).sum(1))<1e-8
                        true=np.arctan2(target[:,2],target[:,3]); angle=np.arctan2(pred[:,2],pred[:,3])
                        difference=np.abs((angle-true+np.pi)%(2*np.pi)-np.pi)*180/np.pi
                        difference[undefined]=180
                        assert np.isclose(xy.mean(),row['xy_mm'],atol=1e-10,rtol=0)
                        assert np.isclose(difference.mean(),row['yaw_deg'],atol=1e-10,rtol=0)
                        assert undefined.sum()==row['undefined_directions']
    screens={}
    for source in (6101,6102):
        improvement={}
        for metric in ('xy_mm','yaw_deg'):
            overall=aggregate[f'{source}_validation_coords_joint']['equal_trajectory'][metric]
            beats=all(overall<aggregate[f'{source}_validation_{m}']['equal_trajectory'][metric] for m in ('joint_only','constant'))
            table={r['episode_id']:r[metric] for r in rows if r['source']==source and r['split']=='validation' and r['method']=='coords_joint'}
            joint={r['episode_id']:r[metric] for r in rows if r['source']==source and r['split']=='validation' and r['method']=='joint_only'}
            count=sum(table[e]<joint[e] for e in table)
            improvement[metric]=dict(beats_joint_and_constant=beats,better_than_joint_trajectories=count)
        screens[str(source)]=dict(metrics=improvement,passes=all(x['beats_joint_and_constant'] and x['better_than_joint_trajectories']>=3 for x in improvement.values()))
    positive=all(s['passes'] for s in screens.values())
    with (OUT/'PER_TRAJECTORY.csv').open('x',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    elapsed=time.monotonic()-started
    actual_bytes=sum(p.stat().st_size for p in OUT.iterdir() if p.is_file())
    assert elapsed<120 and actual_bytes<16*1024**2 and predictions<=9344
    result=dict(status='COMPLETE', reading='POSITIVE_INCREMENTAL_GEOMETRY_SIGNAL' if positive else 'MIXED_OR_NOT_DETECTED',
        contract_sha256=sha(PLAN), activity_s=elapsed, fit_count=len(models), arithmetic_window_predictions=predictions,
        zero_encoder_or_policy_forward=True, policy_updates=0, full_original_split=True, numerical_residuals=fit_residuals,
        independent_saved_prediction_recalculation='PASS', aggregates=aggregate, screens=screens,
        output_sha256={p.name:sha(p) for p in OUT.iterdir() if p.is_file()}, derived_bytes_before_receipt=actual_bytes,
        confirmation=False, truth_used_as_policy_input=False, source_joint_fits='Two numerically identical joint-only fits retained to preserve separate source reporting',
        limits=['Four previously opened validation demonstrations, no new independent set.', 'Linear probe does not establish absent information on failure or control sufficiency on success.',
                'Unequal probe feature counts; incremental linear decodability estimand, not pure visual-causal attribution.',
                'Current demonstration geometry labels cannot diagnose missing G3 online coordinates.', 'No policy method has been trained or validated in this package.'])
    write(OUT/'RESULT.json',result)
    print(json.dumps({k:result[k] for k in ('status','reading','activity_s','fit_count','arithmetic_window_predictions','screens')},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','run']);args=parser.parse_args()
    prepare() if args.action=='prepare' else run()
