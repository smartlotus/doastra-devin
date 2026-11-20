"""Read exact G1 endpoints on the original cached demonstrations, CUDA only.

No optimizer, sampled action, reset or rollout. Physical-unit expected sample
MSE is integrated analytically; it is not an observed closed-loop performance.
"""
from pathlib import Path
import numpy as np
from research.skill_recovery import common, teacher_feature_bridge as bridge
from research.action_effect.model import require_gpu, assert_cuda
from research.p1_closeout import long_term
from .readout import decode


def main():
    import torch
    root = common.ROOT
    report = root / 'reports/chunk_mixture_20261013'
    cfg_path = root / 'plans/20261009_g1_generative/CONTRACT.json'
    cfg = common.read_json(cfg_path)
    source = root / 'research/p1_closeout/long_term.py'
    if common.sha256_file(source) != cfg['runtime_sources'][source.relative_to(root).as_posix()]:
        raise ValueError('G1 original mixture source drift')
    cache_run = root / 'runs/fte_bridge_20261007'
    cache, manifest = bridge.load_cache(cache_run)
    stats_path = cache_run / 'ACTION_STATS.json'
    for p in (stats_path, cache_run / 'FEATURES_MANIFEST.json'):
        expected = cfg['inputs'].get(str(p))
        if expected is None or common.sha256_file(p) != expected:
            raise ValueError('G1 cache/normalization identity mismatch:' + str(p))
    stats = bridge.ActionStats(common.read_json(stats_path))
    scale_m = stats.span.astype(np.float64) / 2
    evidence = {}; saved_arrays = {}
    with common.worker_session(root / '.runtime/g1_mixture_diagnosis_20261013', stage='saved G1 distribution', device='cuda'):
        gpu = require_gpu()
        torch.set_num_threads(4)
        for seed in (6101, 6102):
            run = root / f'runs/g1_generative_20261009/long_term/generative_{seed}'
            receipt = common.read_json(run / 'RESULT.json')
            pointer = common.read_json(run / 'CHECKPOINT.json')['current']
            file = run / pointer['file']
            if common.sha256_file(file) != receipt['checkpoint_sha256'] or pointer['sha256'] != receipt['checkpoint_sha256']:
                raise ValueError('G1 endpoint differs')
            payload = torch.load(file, map_location='cpu', weights_only=False)
            if payload['step'] != 3000 or receipt['contract_digest'] != cfg['digest']:
                raise ValueError('wrong G1 endpoint')
            net = long_term.build_mixture(266, components=4).to('cuda:0')
            net.load_state_dict(payload['model']); net.eval()
            probe = torch.as_tensor(cache['train']['z'][:8],device='cuda:0')
            with torch.inference_mode():
                before = torch.cuda.get_rng_state(0)
                original = net(probe); after = torch.cuda.get_rng_state(0)
                torch.cuda.set_rng_state(before,0)
                sampled, sample_detail = decode(net,probe,'sample')
                assert torch.equal(original,sampled) and torch.equal(after,torch.cuda.get_rng_state(0))
                torch.cuda.set_rng_state(before,0)
                centered, center_detail = decode(net,probe,'component_center')
                assert torch.equal(after,torch.cuda.get_rng_state(0))
                assert torch.equal(sample_detail['component'],center_detail['component'])
                assert torch.equal(sample_detail['noise'],center_detail['noise'])
                assert torch.equal(centered.flatten(1),center_detail['center'])
            scores = {}
            for split, count in (('train',945),('validation',223)):
                data = cache[split]
                if len(data['z']) != count: raise ValueError('original window count differs')
                collected = [[], [], [], []]
                with torch.inference_mode():
                    for start in range(0, count, 64):
                        x = torch.as_tensor(data['z'][start:start+64], device='cuda:0')
                        assert_cuda(net, x)
                        for dst, value in zip(collected, net.distribution(x)):
                            dst.append(value.cpu().numpy())
                        collected[3].append(net.net(x).reshape(-1,4,25)[:,:,13:].cpu().numpy())
                logits, means, logstd, raw_logstd = [np.concatenate(v).astype(np.float64) for v in collected]
                assert np.array_equal(np.clip(raw_logstd,-4.6,0).astype(np.float32),logstd.astype(np.float32))
                probs = np.exp(logits-logits.max(1,keepdims=True)); probs /= probs.sum(1,keepdims=True)
                means = means.reshape(count,4,6,2)
                sd = np.exp(logstd).reshape(count,4,6,2)*scale_m
                physical = (means+1)*scale_m+stats.minimum.astype(np.float64)
                labels = data['labels'].astype(np.float64)
                mean = (probs[:,:,None,None]*physical).sum(1)
                selected = probs.argmax(1); component = physical[np.arange(count),selected]
                selected_sd = sd[np.arange(count),selected]
                selected_raw = raw_logstd[np.arange(count),selected]
                squared_bias = (probs[:,:,None,None]*(physical-labels[:,None])**2).sum(1)
                noise = (probs[:,:,None,None]*sd**2).sum(1)
                between = (probs[:,:,None,None]*(physical-mean[:,None])**2).sum(1)
                expected_mse = float((squared_bias+noise).mean())
                mean_mse = float(((mean-labels)**2).mean())
                # Total variance decomposition checks units and mixture axes.
                assert np.isclose(expected_mse,mean_mse+float(between.mean())+float(noise.mean()),rtol=0,atol=1e-14)
                scores[split] = {'windows': count,'episodes':len(set(data['episodes'])),
                    'mean_mae_mm':float(np.abs(mean-labels).mean()*1000),
                    'component_mae_mm':float(np.abs(component-labels).mean()*1000),
                    'mean_rmse_mm':float(np.sqrt(mean_mse)*1000),
                    'component_rmse_mm':float(np.sqrt(((component-labels)**2).mean())*1000),
                    'expected_sample_rmse_mm':float(np.sqrt(expected_mse)*1000),
                    'within_component_noise_rms_mm':float(np.sqrt(noise.mean())*1000),
                    'between_component_rms_mm':float(np.sqrt(between.mean())*1000),
                    'mean_to_component_rms_mm':float(np.sqrt(((mean-component)**2).mean())*1000),
                    'selected_component_noise_rms_mm':float(np.sqrt((selected_sd**2).mean())*1000),
                    'selected_raw_logstd_above_clamp_fraction':float((selected_raw>0).mean()),
                    'mean_top_probability':float(probs.max(1).mean()),
                    'top_component_counts':np.bincount(selected,minlength=4).tolist()}
                prefix = f's{seed}_{split}_'
                for k,v in {'logits':logits,'means_physical':physical,'std_physical':sd,'raw_logstd':raw_logstd,
                            'labels':labels,'episode':np.asarray(data['episodes'])}.items():saved_arrays[prefix+k]=v
            evidence[str(seed)]={'endpoint_sha256':receipt['checkpoint_sha256'],'scores':scores,
                'original_sample_and_rng_bit_exact':True,'noise_removal_preserves_categorical_and_rng':True}
            del net
        report.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(report/'G1_PREDICTIONS.npz',**saved_arrays)
        result={'status':'PASS','gpu':gpu,'original_contract_digest':cfg['digest'],
                'diagnostic_source_sha256':common.sha256_file(__file__),
                'source_sha256':common.sha256_file(source),'cache_manifest_sha256':common.sha256_file(cache_run/'FEATURES_MANIFEST.json'),
                'predictions_sha256':common.sha256_file(report/'G1_PREDICTIONS.npz'),
                'arms':evidence,'optimizer_updates':0,'new_episodes':0,
                'scope':'Original demonstration windows, not G1 failed rollout observations; analytic sampling error does not identify closed-loop failure cause.'}
        common.write_json(report/'G1_SAVED_DIAGNOSIS.json',result)
        print(result)


if __name__ == '__main__':main()
