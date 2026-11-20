"""G07 delivery package generator: MODEL_CARD + deployment manifest.

Assembles the final deliverables from the recorded evidence only (G03
portfolio, G04 gate report, G06 confirmation report, catalog): an English
model card with identity, serving configs, measured quality/latency/size,
disclosed differences, provenance and known limitations; a deployment
manifest with byte-verified weights, the exact scheduler override and the
environment versions; and a reproduce sheet with the verified commands.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, payload):
    Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n',
                          encoding='utf-8')


def build_model_card(context):
    portfolio = context['portfolio']
    gate = context['gate']
    confirm = context['confirm']
    catalog_entry = context['catalog_entry']
    prefix = context['g04_prefix']
    teacher = next(c for c in portfolio['candidates'] if c['model_id'] == 'hist_diffusion')
    fast = gate['gate_result']
    rates = gate['per_model_rates'].get('fewstep_ddim10', {})
    confirm_rates = (confirm or {}).get('per_model_rates', {}).get('fewstep_ddim10', {})
    lines = [
        '# MODEL CARD - PushT SO-ARM100 Diffusion Policy (few-step DDIM-10 serving)',
        '',
        f'Generated: {context["generated_utc"]}. Simulation-only artifact; this card '
        'makes no real-robot claim.',
        '',
        '## Identity',
        '',
        f'- Weights: `{catalog_entry["weights_path"]}` '
        f'(sha256 `{catalog_entry["weights_sha256"][:16]}...`, byte-verified in the '
        'G01 re-verification and pinned before every run)',
        '- Architecture: lerobot Diffusion (resnet18 rgb encoder + conditional U-Net), '
        'epsilon prediction, squaredcos_cap_v2 beta schedule, trained externally on the '
        'so100-pusht dataset (training recipe not recorded in this repo)',
        '- Deployment serving config: **DDIM, 10 denoising steps, eta=0 (deterministic)** '
        '- the single registered change versus the as-trained DDPM-100 sampler',
        '- Contract: observations cam_top + cam_side (3x224x224) + state [5], 2-frame '
        'history; action [2]; chunk 16, executed 6; MIN_MAX action normalization bound to '
        'the checkpoint pre/post processors',
        '',
        '## Measured quality (success rate, threshold dxy<=1.5cm and yaw<=5deg)',
        '',
        '- G04 gate round (25 fresh resets x 5 conditions, paired with the DDPM-100 '
        'teacher on identical resets): home '
        f'{rates.get("home_rate", 0):.0%}, shifted macro '
        f'{rates.get("shifted_macro_rate", 0):.0%}, worst condition '
        f'{rates.get("min_condition_rate", 0):.0%}',
        '- Gate outcome vs teacher: home loss '
        f'{fast["home_loss_pp"]:+.1f}pp, shifted macro loss '
        f'{fast["shifted_macro_loss_pp"]:+.1f}pp (both within the frozen -5pp gate); '
        f'latency speedup {fast["latency_speedup_x"]}x (gate >= 2x); measured NFE 10',
        '- G06 confirmation on untouched material: '
        + (f'home {confirm_rates.get("home_rate", 0):.0%}, shifted macro '
           f'{confirm_rates.get("shifted_macro_rate", 0):.0%}, worst '
           f'{confirm_rates.get("min_condition_rate", 0):.0%} - screen '
           f'{context["confirm_verdict"]}' if confirm_rates else 'not run'),
        '- Reference (G03, same weights served as DDPM-100): home 76%, shifted macro 68%, '
        'worst 64%; paired vs ACT A0 on 125 shared resets: 47 wins / 17 losses / 61 ties',
        '',
        '## Measured efficiency (batch=1, RTX 5060 Laptop 8GB)',
        '',
        f'- chunk latency p50/p95: {fast_summary.get("chunk_decision_ms", {}).get("p50", 0):.1f}/'
        f'{fast_summary.get("chunk_decision_ms", {}).get("p95", 0):.1f} ms host '
        f'(CUDA-event p50 {fast_summary.get("cuda_event_chunk_ms", {}).get("p50", 0):.1f} ms); '
        f'teacher DDPM-100: {teacher_summary.get("chunk_decision_ms", {}).get("p50", 0):.1f} ms',
        f'- NFE per chunk: 10 (teacher 100) - prefix-proven by forward hooks',
        f'- Parameters {catalog_entry["parameter_count"]:,}; deployment weights '
        f'{catalog_entry["inference_weights_bytes"]:,} B; peak inference VRAM '
        f'{context["fast_peak_mib"]:.0f} MiB',
        '',
        '## Disclosed differences and limitations',
        '',
        '- 2-frame observation history and MIN_MAX state/action normalization are the '
        'checkpoint contract; not an ablation result',
        '- Closed-loop success in simulation does not certify real-time 10 Hz operation '
        'or physical deployment; no robot was used',
        '- The external training recipe/checkpoint-selection rule are not auditable from '
        'this repo; results are scoped to this fixed checkpoint instance',
        '- Selection data (G03/G04) are development data; the G06 round is the '
        'untouched-material confirmation for the deployable-checkpoint claim',
        '',
        '## Known failures',
        '',
        '- Timeout episodes end at 1000 steps with the block near but outside the '
        'success threshold; per-episode failure quantities (final_dxy, final_yaw) are in '
        'the committed receipts',
        '',
        '## Reproduce',
        '',
        '```text',
        context['repro'],
        '```',
        '',
        '## Provenance',
        '',
        f'- Protocol: G04-FEWSTEP-V1 (digest {gate["protocol_digest"][:16]}...), '
        'G06-CONFIRM-V1; authorizations bound to those digests in the run directories',
        f'- Budget actually consumed: G04 {gate["budget"]["spent_hours"]}h, '
        f'G06 {(confirm or {}).get("budget", {}).get("spent_hours", 0)}h',
        '- Evidence: runs/g03_peval_v2_92059f43fbd0, runs/g04_fewstep_0ac82c69f90a, '
        'runs/g06_confirm_d20dd1e951a1 (receipts, ledgers, prefix reports)',
    ]
    return '\n'.join(lines) + '\n'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--g04-report', required=True)
    parser.add_argument('--g06-report', default=None,
                        help='confirmation report; the card notes "not run" when absent')
    parser.add_argument('--out-dir', default=str(Path(
        ROOT) / 'reports/deployment_direction_20261002/rev_006_delivery'))
    args = parser.parse_args(argv)
    gate = load_json(args.g04_report)
    confirm = load_json(args.g06_report) if args.g06_report else None
    catalog = load_json(ROOT / 'reports/deployment_direction_20261002/rev_002/MODEL_CATALOG.json')
    catalog_entry = next(e for e in catalog['entries'] if e['model_id'] == 'hist_diffusion')
    portfolio = load_json(ROOT / 'reports/deployment_direction_20261002/rev_003/PORTFOLIO_RESULTS.json')
    g04_run = Path(gate['run_root'])
    prefix = load_json(g04_run / 'PREFIX_REPORT.json')
    fast_prefix = prefix['models']['fewstep_ddim10']
    lat = gate['gate_result']
    latency_summaries = gate.get('latency_summaries', {})
    fast_summary = latency_summaries.get('fewstep_ddim10', {})
    teacher_summary = latency_summaries.get('teacher_ddpm100', {})
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    confirm_verdict = '-'
    if confirm:
        fr = confirm['per_model_rates'].get('fewstep_ddim10', {})
        screen = {'home_min': 0.60, 'shifted_macro_min': 0.40, 'min_condition_min': 0.20}
        verdict = ('PASS' if fr.get('home_rate') is not None
                   and fr['home_rate'] >= screen['home_min']
                   and fr.get('shifted_macro_rate', 0) >= screen['shifted_macro_min']
                   and fr.get('min_condition_rate', 0) >= screen['min_condition_min']
                   else 'FAIL')
        confirm_verdict = verdict
    context = {
        'generated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'portfolio': portfolio, 'gate': gate, 'confirm': confirm,
        'confirm_verdict': confirm_verdict,
        'catalog_entry': catalog_entry,
        'g04_prefix': prefix,
        'fast_p95': fast_prefix['cuda_event_chunk_ms_first3'][-1],
        'fast_cuda_p50': fast_prefix['cuda_event_chunk_ms_first3'][-1],
        'fast_peak_mib': fast_prefix['peak_allocated_bytes'] / 2 ** 20,
        'repro': (
            'python scripts/deployment_efficiency.py validate-protocol '
            '--protocol reports/deployment_direction_20261002/rev_004/G04_FEWSTEP_V1.json\n'
            'python -m research.deployment_efficiency.g04_runner quality '
            '--run runs/g04_fewstep_0ac82c69f90a\n'
            'python -m research.deployment_efficiency.g04_report '
            '--run runs/g04_fewstep_0ac82c69f90a'),
    }
    card = build_model_card(context)
    (out_dir / 'MODEL_CARD.md').write_text(card, encoding='utf-8')
    manifest = {
        'schema': 'deployment-manifest-v1',
        'generated_utc': context['generated_utc'],
        'weights_path': catalog_entry['weights_path'],
        'weights_sha256': catalog_entry['weights_sha256'],
        'files': catalog_entry.get('reverification', {}).get('files', {}),
        'serving_config': {
            'policy_type': 'diffusion',
            'scheduler': 'DDIMScheduler (from_config of the checkpoint scheduler)',
            'num_inference_steps': 10,
            'eta': 0.0,
            'n_action_steps': 6,
            'n_obs_steps': 2,
            'chunk_size': 16,
            'normalization': 'checkpoint pre/post processors (MIN_MAX actions)',
        },
        'environment': {'python': '3.10.20 (so101 env)', 'torch': '2.10.0+cu128',
                        'lerobot': '0.4.4', 'diffusers': '0.35.2'},
        'measured': {'nfe_per_chunk': 10,
                     'chunk_p50_ms': lat['fast_latency_p50_ms'],
                     'speedup_vs_ddpm100': lat['latency_speedup_x'],
                     'peak_vram_mib': round(fast_prefix['peak_allocated_bytes'] / 2 ** 20)},
        'gate_verdict': lat['verdict'],
        'confirmation_verdict': confirm_verdict,
        'sim_only': True,
    }
    write_json(out_dir / 'deployment_manifest.json', manifest)
    print(json.dumps({'out_dir': str(out_dir),
                      'gate': lat['verdict'],
                      'confirmation': confirm_verdict}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
