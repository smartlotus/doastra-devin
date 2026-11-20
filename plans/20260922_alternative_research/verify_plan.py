"""Validate this planning package, without importing experiment code or running models."""
from pathlib import Path
import hashlib
import json
import math
import re
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
spec = json.loads((HERE/'EXECUTION_SPEC.json').read_text(encoding='utf-8'))
audit = json.loads((HERE/'ASSET_AUDIT.json').read_text(encoding='utf-8'))
checks = []

def check(name, condition):
    checks.append({'check': name, 'pass': bool(condition)})

check('design_not_launchable', spec['status'] == 'DESIGN_ONLY_NOT_LAUNCHABLE')
check('no_formal_authorization', not spec['authorization_recorded_by_this_document']['formal_launch'])
check('audit_counts', (audit['total_records'], audit['total_valid'], audit['total_successes']) == (24600,24296,3822))
check('seventeen_nodes', len(audit['nodes']) == 17)
check('source_gates_agree', audit['all_gate_counts_agree'])
samples = [s for n in audit['nodes'] for s in n['trace_samples']]
check('34_sampled_traces', len(samples) == 34)
check('sampled_traces_verified', all(s['sha256_matches'] and s['all_finite'] for s in samples))
for cohort, nodes in [('act_source',audit['nodes'][:9]), ('diffusion_source',audit['nodes'][9:])]:
    for field, expected in [('records','expected_records'),('valid','expected_valid'),('successes','expected_successes')]:
        check(cohort+'_'+field, sum(n[field] for n in nodes) == spec['A'][cohort][expected])
b = spec['B']['formal_matrix']
check('B_formal_960', b['models']*b['resets']*len(b['inference_repeats'])*len(b['rng_protocols'])*len(b['layouts']) == b['episodes'] == 960)
check('B_formal_96_batches', b['episodes']//b['batch_size'] == b['atomic_batch_jobs'] == 96)
p = spec['B']['micro_probe']
check('B_probe_960_requests', p['models']*p['development_resets']*p['noise_repeats']*len(p['batch_sizes'])*len(p['layouts'])*len(p['rng_protocols'])*p['exact_replays'] == p['request_equivalent_chunk_outputs'] == 960)
r = spec['B']['state_rehearsal']
check('B_rehearsal_40', r['development_resets']*len(r['rng_protocols'])*len(r['layouts']) == r['episodes'] == 40)
check('B_gpu_caps', p['gpu_active_hours_cap']+r['gpu_active_hours_cap_including_retries']+spec['B']['budgets']['formal_gpu_active_hours_cap'] == spec['B']['budgets']['all_gpu_active_hours_cap'] == 24)
a = spec['A']['optional_shadow']
check('A_shadow_600', len(a['models'])*a['resets_per_model'] == a['episodes'] == 600)
check('A_shadow_split', a['calibration_resets_per_model']+a['test_resets_per_model'] == a['resets_per_model'])
check('binomial_zero_error_59_needed', 1-0.05**(1/59) < .05 < 1-0.05**(1/58))
check('quantile_19_minimum', math.ceil((19+1)*.95) <= 19 and math.ceil((18+1)*.95) > 18)
for relative in a['models']+spec['B']['models']:
    check('checkpoint_exists:'+relative, (ROOT/relative).is_dir())
for relative, expected in audit['source_hashes'].items():
    path = ROOT/relative
    check('inspected_source_unchanged:'+relative, path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == expected)
links = []
for path in sorted(HERE.glob('*.md')):
    for target in re.findall(r'\]\(([^)]+)\)', path.read_text(encoding='utf-8')):
        if target.startswith(('https://','http://','#')):
            continue
        resolved = (path.parent/target.split('#')[0]).resolve()
        links.append((path.name,target))
        check('local_link:'+path.name+':'+target, resolved.exists())
summary = {'created_utc': datetime.now(timezone.utc).isoformat(), 'scope': 'Local planning consistency, paths, arithmetic, stored asset-audit checks, and inspected source hashes. Not implementation, literature novelty, full trace integrity or experiment acceptance.',
           'verdict': 'PASS' if all(c['pass'] for c in checks) else 'FAIL',
           'check_count': len(checks), 'local_links_checked': len(links), 'checks': checks}
(HERE/'PLAN_VERIFICATION.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
print(json.dumps({k:v for k,v in summary.items() if k != 'checks'}, indent=2))
for c in checks:
    if not c['pass']:
        print('FAIL', c['check'])
raise SystemExit(0 if summary['verdict']=='PASS' else 1)
