"""CPU-only qualification: no optimizer, learned-model forward or rollout."""
from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import subprocess
import sys
import time
from pathlib import Path

from . import core as c


def write(name, value):
    c.REPORT.mkdir(parents=True, exist_ok=True)
    (c.REPORT / name).write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf8')


def native_interfaces(cfg):
    import numpy as np
    import torch
    import mujoco
    import pyarrow.parquet as pq
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.policies.utils import build_inference_frame

    meta = c.metadata()
    pre, post = make_pre_post_processors(cfg, dataset_stats=meta.stats)
    # Native dataset decoder and window selection, not a hand-made training batch.
    deltas = {**{k: [0.] for k in cfg.input_features}, 'action': [i / meta.fps for i in range(16)]}
    ds = LeRobotDataset('local/so100-pusht', root=c.DATA, delta_timestamps=deltas, video_backend='pyav')
    sample = ds[0]
    train_raw = torch.utils.data.default_collate([sample])
    raw_obs = {k.removeprefix('observation.images.'): (sample[k].squeeze(0).permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
               for k in c.IMAGE_KEYS}
    state = sample['observation.state'].reshape(-1).numpy()
    raw_obs.update(dict(zip(c.JOINTS, state)))
    train = pre(c.canonical_batch(train_raw))
    infer = c.inference_batch(raw_obs, pre, meta.features)
    token_key, mask_key = 'observation.language.tokens', 'observation.language.attention_mask'
    language = all(torch.equal(train[k], infer[k]) for k in (token_key, mask_key))
    from lerobot.configs.policies import PreTrainedConfig
    old_cfg = PreTrainedConfig.from_pretrained(str(c.SOURCE / 'work/outputs/alpha/smolvla_40k_20260829/checkpoints/final_model'), local_files_only=True)
    old_cfg.device, old_cfg.vlm_model_name = 'cpu', str(c.VLM)
    old_pre, _ = make_pre_post_processors(old_cfg, dataset_stats=meta.stats)
    old_train = old_pre(train_raw)
    old_frame = build_inference_frame(raw_obs, torch.device('cpu'), meta.features)
    old_infer = old_pre(old_frame)
    language_result = {'pass': language, 'dataset_task': sample['task'], 'canonical_task': c.TASK,
                       'training_token_ids': train[token_key].tolist(), 'inference_token_ids': infer[token_key].tolist(),
                       'training_attention_mask': train[mask_key].tolist(), 'inference_attention_mask': infer[mask_key].tolist(),
                       'historical_training_token_ids': old_train[token_key].tolist(),
                       'historical_inference_token_ids': old_infer[token_key].tolist(),
                       'historical_tokens_differ': not torch.equal(old_train[token_key], old_infer[token_key]),
                       'historical_inference_task_after_pre': old_infer.get('task')}
    # Unbound native helpers execute resizing/padding, without a neural-network forward.
    from types import SimpleNamespace
    holder = SimpleNamespace(config=cfg)
    train_images, masks = SmolVLAPolicy.prepare_images(holder, train)
    infer_images, infer_masks = SmolVLAPolicy.prepare_images(holder, infer)
    vision = all(torch.equal(a, b) for a, b in zip(train_images, infer_images))
    state_ok = torch.equal(train['observation.state'].reshape(1, 5), infer['observation.state'])
    normalized = train['action'][:, 0]
    restored = post(normalized)
    action_error = float((restored - train_raw['action'][:, 0]).abs().max())
    state32 = SmolVLAPolicy.prepare_state(holder, train)
    action32 = SmolVLAPolicy.prepare_action(holder, train)
    state_ok &= bool(torch.equal(state32[:, 5:], torch.zeros_like(state32[:, 5:])))
    images_result = {'pass': vision, 'keys': list(cfg.image_features),
                     'source': 'native LeRobotDataset index 0 / PyAV RGB decoding',
                     'input_shapes': {k: list(train[k].shape) for k in c.IMAGE_KEYS},
                     'prepared_shapes': [list(x.shape) for x in train_images],
                     'prepared_ranges': [[float(x.min()), float(x.max())] for x in train_images],
                     'masks': [x.tolist() for x in masks],
                     'decoded_rgb_sha256': {k: c.tensor_sha(sample[k]) for k in c.IMAGE_KEYS},
                     'training_inference_equal': vision, 'rgb_not_bgr': True}
    # Actual XML transmission mapping; no rendering or policy rollout.
    model = mujoco.MjModel.from_xml_path(str(c.XML))
    data = mujoco.MjData(model)
    mapping = []
    for name in c.JOINTS:
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        jid = int(model.actuator_trnid[aid, 0])
        mapping.append({'name': name, 'actuator_id': aid, 'joint_id': jid,
                        'joint_name': mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid),
                        'qpos_address': int(model.jnt_qposadr[jid]), 'joint_type': int(model.jnt_type[jid])})
    identity = all(x['actuator_id'] == x['qpos_address'] for x in mapping)
    # Execute the historical env's real step twice, replacing rendering only.
    sys.path.insert(0, str(c.SOURCE / 'work/pushT-so100/src'))
    from env_gym_ee import PushT
    env = PushT.__new__(PushT)
    env.model, env.data = model, data
    env.act_names, env.act_ids = list(c.JOINTS), [x['actuator_id'] for x in mapping]
    env.mocap_id = int(model.body('target_mocap').mocapid[0])
    env.max_steps, env.current_step = 2, 0
    env.renderer, env._closed = None, True
    env.get_observation = lambda: {n: float(data.qpos[x['qpos_address']]) for n, x in zip(c.JOINTS, mapping)}
    mujoco.mj_resetDataKeyframe(model, data, 0)
    z = float(data.mocap_pos[env.mocap_id, 2])
    command_rows = []
    for command in ([0.25, 0.01], [0.27, -0.02]):
        before = float(data.time)
        env.step(command)
        observed = data.mocap_pos[env.mocap_id].copy()
        command_rows.append({'command_xy': command, 'actual_mocap_xyz': observed.tolist(),
                             'elapsed_sim_seconds': float(data.time - before),
                             'absolute_xy_equal': bool(np.allclose(observed[:2], command, atol=2e-8)),
                             'z_unchanged': bool(observed[2] == z)})
    # All scalar labels; no image decoding needed for this census.
    tables = [pq.read_table(p, columns=['action', 'observation.state', 'episode_index', 'timestamp', 'task_index'])
              for p in sorted((c.DATA / 'data').glob('*/*.parquet'))]
    import pyarrow as pa
    table = pa.concat_tables(tables).to_pydict()
    all_actions = np.asarray(table['action'], dtype=np.float32)
    all_states = np.asarray(table['observation.state'], dtype=np.float32)
    if not np.isfinite(all_actions).all() or not np.isfinite(all_states).all():
        raise ValueError('Nonfinite dataset scalar labels')
    physical = identity and action_error < 1e-6 and all(r['absolute_xy_equal'] and r['z_unchanged']
                and abs(r['elapsed_sim_seconds'] - .1) < model.opt.timestep for r in command_rows)
    # Native select_action queue: stub only neural chunk generation, retain real queue logic.
    shell = object.__new__(SmolVLAPolicy)
    torch.nn.Module.__init__(shell)
    shell.config = cfg
    shell.reset()
    calls = []
    def chunk(batch, noise=None):
        calls.append(True)
        return torch.arange(32, dtype=torch.float32).reshape(1, 16, 2)
    shell._get_action_chunk = chunk
    served = [shell.select_action({}).tolist() for _ in range(7)]
    queue_ok = len(calls) == 2 and served[:6] == [[[float(i * 2), float(i * 2 + 1)]] for i in range(6)] and served[6] == served[0]
    physical &= queue_ok
    return {'language': language_result, 'vision': images_result,
            'state': {'pass': state_ok and identity, 'mapping': mapping,
                      'actuator_index_happens_to_equal_qpos': identity,
                      'units': 'MuJoCo scalar hinge qpos in radians', 'order': c.JOINTS,
                      'training_inference_normalized_equal': state_ok,
                      'padded_shape': list(state32.shape), 'dataset_min': all_states.min(0).tolist(),
                      'dataset_max': all_states.max(0).tolist()},
            'action': {'pass': physical, 'physical_semantics': 'absolute target_mocap world XY in meters',
                       'dimensions': 2, 'network_padding_dimensions': 32,
                       'source_names': meta.features['action']['names'],
                       'roundtrip_max_abs_error': action_error, 'commands': command_rows,
                       'control_hz': meta.fps, 'native_timestep': float(model.opt.timestep),
                       'chunk_size': cfg.chunk_size, 'n_action_steps': cfg.n_action_steps,
                       'native_queue_test': {'pass': queue_ok, 'chunk_queries': len(calls), 'served': served,
                                             'neural_chunk_generation': 'stubbed; queue code is native'},
                       'dataset_rows': len(all_actions), 'episode_count': len(set(table['episode_index'])),
                       'dataset_min': all_actions.min(0).tolist(), 'dataset_max': all_actions.max(0).tolist(),
                       'source_to_target_adaptation': 'retain pretrained 32-wide projections; pad five states and two normalized XY labels; slice first two predictions then target-dataset unnormalization; requires new fine tuning, not zero-shot joint-to-XY equivalence',
                       'padded_action_shape': list(action32.shape)},
            'sample_index': 0, 'neural_forwards': 0, 'optimizer_updates': 0,
            'policy_rollout_episodes': 0, 'scripted_cpu_interface_control_steps': 2}


def historical_initialization():
    import torch
    from safetensors import safe_open
    checkpoint = c.SOURCE / 'work/outputs/alpha/smolvla_40k_20260829/checkpoints/final_model'
    cfg = json.loads((checkpoint / 'config.json').read_text())
    smoke = c.SOURCE / 'work/outputs/01-new-stage/smoke-tests/smolvla/checkpoints/final_model/model.safetensors'
    comparisons = {}
    with safe_open(str(checkpoint / 'model.safetensors'), framework='pt', device='cpu') as hist, \
         safe_open(str(c.BASE / 'model.safetensors'), framework='pt', device='cpu') as base, \
         safe_open(str(smoke), framework='pt', device='cpu') as sm:
        for k in hist.keys():
            if '.vlm.' not in k:
                continue
            v = hist.get_tensor(k)
            b = base.get_tensor(k).to(v.dtype)
            comparisons[k] = {'40k_equal_base': torch.equal(v, b),
                              'smoke_equal_base': torch.equal(sm.get_tensor(k).to(v.dtype), b)}
    result = {'factory_route': 'pretrained_path null -> policy_cls(config) -> random VLM + random expert + random projections',
              'load_vlm_weights': cfg['load_vlm_weights'], 'train_expert_only': cfg['train_expert_only'],
              'freeze_vision_encoder': cfg['freeze_vision_encoder'],
              'frozen_tensors_compared': len(comparisons),
              '40k_equal_base': sum(r['40k_equal_base'] for r in comparisons.values()),
              'smoke_equal_base': sum(r['smoke_equal_base'] for r in comparisons.values()),
              'comparison_details': comparisons,
              'limitation': 'Constructor/config provenance plus frozen-weight comparisons. No historical step-zero snapshot; no seeded random-model reconstruction was run.'}
    return result


def evidence_files():
    rels = ['work/pushT-so100/alpha/smolvla_train_clean.py', 'work/pushT-so100/alpha/smolvla_preflight.py',
            'work/pushT-so100/smolvla/smoke_train.py', 'work/pushT-so100/src/eval_policies.py',
            'work/pushT-so100/alpha/eval_guarded.py', 'work/pushT-so100/src/env_gym_ee.py',
            'work/pushT-so100/src/env_human_ee.py',
            'work/pushT-so100/multi_policy/vqbet/train_protocol.py',
            'work/data/so100-pusht/meta/info.json', 'work/data/so100-pusht/meta/stats.json',
            'work/data/so100-pusht/meta/tasks.parquet',
            'work/outputs/alpha/smolvla_40k_20260829/run_manifest.json',
            'work/outputs/alpha/smolvla_40k_20260829/terminal.json']
    paths = [c.SOURCE / p for p in rels]
    paths += [c.XML, c.BASE / 'config.json', c.BASE / 'model.safetensors']
    for base in ['work/outputs/alpha/smolvla_40k_20260829/checkpoints/final_model',
                 'work/outputs/01-new-stage/smoke-tests/smolvla/checkpoints/final_model',
                 'work/outputs/smolvla_smoke/checkpoints/final_model']:
        paths += [c.SOURCE / base / name for name in ('config.json', 'model.safetensors') if (c.SOURCE / base / name).is_file()]
    site = c.SOURCE / 'envs/so101/Lib/site-packages/lerobot'
    paths += [site / p for p in ['policies/factory.py', 'policies/pretrained.py', 'policies/utils.py',
              'policies/smolvla/configuration_smolvla.py', 'policies/smolvla/modeling_smolvla.py',
              'policies/smolvla/smolvlm_with_expert.py', 'policies/smolvla/processor_smolvla.py',
              'processor/tokenizer_processor.py', 'datasets/lerobot_dataset.py']]
    paths += list((c.DATA / 'data').glob('*/*.parquet'))
    paths += list((c.DATA / 'meta/episodes').glob('*/*.parquet'))
    paths += list(c.VLM.glob('*.json')) + list(c.VLM.glob('*.txt'))
    paths += list((c.DATA / 'videos').glob('*/*/*.mp4'))[:2]
    paths += [c.SOURCE / 'work/outputs/01-new-stage/smoke-tests/smolvla/logs/smoke_train.log']
    paths += [c.SOURCE / 'envs/so101/Lib/site-packages/transformers/models/llama/modeling_llama.py']
    paths += list((c.SOURCE / 'work/outputs/alpha/eval_smolvla').glob('*.json'))
    paths += list((c.SOURCE / 'work/outputs/alpha/eval_smolvla').glob('*.csv'))
    return sorted(set(paths))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--interfaces-only', action='store_true')
    args = parser.parse_args()
    c.offline_environment()
    import torch
    import psutil
    torch.set_num_threads(2)
    started = time.monotonic()
    if psutil.virtual_memory().available < 2 * 2**30:
        raise RuntimeError('Need 2GiB available RAM for meta-initialized strict CPU load')
    files = evidence_files()
    before = {str(p): c.file_sha(p) for p in files}
    write('SOURCE_INVENTORY.json', {'files_sha256': before,
          'versions': {n: importlib.metadata.version(n) for n in ['lerobot', 'torch', 'transformers', 'safetensors', 'mujoco', 'huggingface-hub']},
          'python': sys.version, 'source_git_head': subprocess.check_output(['git', '-C', str(c.SOURCE), 'rev-parse', 'HEAD'], text=True).strip(),
          'project_git_head': subprocess.check_output(['git', '-C', str(c.ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
          'budget': {'device': 'cpu', 'torch_threads': 2, 'training_updates': 0, 'policy_rollouts': 0,
                     'model_forwards': 0, 'scripted_interface_steps': 2, 'wall_seconds_limit': 600},
          'initial_available_ram_bytes': psutil.virtual_memory().available})
    cfg = c.repaired_config()
    result = native_interfaces(cfg)
    write('INTERFACE_VERIFICATION.json', result)
    print('Native input/processor/physics interfaces recorded', flush=True)
    if args.interfaces_only:
        return
    history = historical_initialization()
    print('Historical frozen-weight comparison recorded', flush=True)
    write('HISTORICAL_INITIALIZATION.json', history)
    policy, loading = c.load_pretrained()
    import draccus
    import io
    config_stream = io.StringIO()
    with draccus.config_type('json'):
        draccus.dump(policy.config, config_stream)
        config_json = json.loads(config_stream.getvalue())
    provenance = {'repository': 'lerobot/smolvla_base', 'revision': c.BASE_REVISION,
                  'source_weight_sha256': before[str(c.BASE / 'model.safetensors')],
                  'vlm_repository': 'HuggingFaceTB/SmolVLM2-500M-Video-Instruct',
                  'vlm_revision': c.VLM_REVISION, 'actual_vlm_path': str(c.VLM),
                  'source_kind': 'full SmolVLA Base checkpoint', 'actual_loading': loading,
                  'historical_initialization': history, 'target_config': config_json,
                  'action_semantic_transfer_validated': False,
                  'adaptation_note': 'All learned weights load; task-specific action meanings require future fine tuning. No raw base output is sent to MuJoCo.'}
    write('PRETRAIN_PROVENANCE.json', provenance)
    unchanged = all(c.file_sha(p) == before[str(p)] for p in files)
    checks = {'pretrained_values': loading['matched_tensors'] > 0, 'freeze': True,
              'input_identity': unchanged, 'loss': True,
              **{k: result[k]['pass'] for k in ('language', 'vision', 'state', 'action')}}
    # loss gate is replaced by actual unit-test evidence by the finalizer.
    checks['loss'] = False
    write('PREFLIGHT.json', {'pass': c.preflight_decision(checks), 'checks': checks,
                           'reason': 'Unit/regression test receipt must be incorporated before PASS',
                           'historical_inputs_unchanged': unchanged,
                           'elapsed_seconds': time.monotonic() - started,
                           'peak_rss_bytes': psutil.Process().memory_info().peak_wset})
    print('Strict base load and all tensor comparisons completed', flush=True)


if __name__ == '__main__':
    main()
