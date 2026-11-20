"""N8 closure ledger: reconcile every registered cell of the three N8 runs before any analysis.

E0 of plans/20260921_n8_complete_closure. Read-only over runs/, configs/ and reports/. Writes
CELL_COMPLETENESS.csv, SOURCE_HASHES.json, EXCLUDED_RESETS.csv, EVIDENCE_INVENTORY.json,
NODE_MEMBERSHIP.json and INTEGRITY_RECEIPT.json into the target package and refuses to overwrite any
of them. A missing planned cell, an identity mismatch or a failed integrity check is a blocker:
nothing is written and the process exits non-zero, because a package built on unreconciled evidence
is worse than no package.

What is checked, per registered node:
  * run level: the frozen manifest's registered config still equals the config on disk, and the
    hashed inputs (bundle, frozen member split) still match the files they were recorded against;
  * membership: the plan contains exactly the arm x seed cells the frozen configuration registers,
    with the registered update counts and one train/eval pair per cell, and the run's own terminal
    summary agrees with the plan and with the node directories on disk. A manifest whose plan had
    been shortened is therefore refused rather than reported as a complete smaller run;
  * training: terminal receipt COMPLETE/trained/full updates, the recorded schedule denominator,
    the checkpoint it names exists, and every file in that checkpoint's receipt still hashes to
    itself (verify_checkpoint re-reads the files, so this is a real integrity pass);
  * evaluation: PASS gate at the full registered count, unique reset seeds on the registered window
    and condition, the on-disk episode count matching the gate, the node manifest naming the
    checkpoint the training terminal produced, and the manifest's checkpoint_hash equalling the
    re-read hash of the weights the gate ran against. Every committed episode is then re-opened
    through spatial.workflow.verify_records, which recomputes the job identity hash, the record
    metadata against the frozen job, the trace file's sha256 against the recorded fingerprint and
    the trace array shapes, and reports any episode file that no job asked for;
  * pair level: the within-seed 1000/4000 branches share the same reset window, and the marginal
    valid sets of both recipes are recorded with their intersection.

What the record audit is and is not: it re-reads every committed episode of every registered cell
(coverage `full`, not sampled), so a duplicated, altered or extra job, or a trace whose bytes no
longer match its fingerprint, is a blocker. It does not re-run a single rollout: it cannot show that
the recorded arrays are what this simulator would produce again, only that the files on disk are
self-consistent with the identities they were written under.

Usage: python -B scripts/n8_closure.py [--package reports/post_n8_closure_v2_20260921]
"""
import argparse
import datetime as dt
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
from spatial.core import digest, file_hash, inside, read_json  # noqa: E402
from spatial.student_train import verify_checkpoint  # noqa: E402
from spatial.workflow import verify_records  # noqa: E402
import pf_evidence as ev  # noqa: E402

PACKAGE = ROOT / 'reports/post_n8_closure_20260921'
LEDGER_FILES = ('CELL_COMPLETENESS.csv', 'SOURCE_HASHES.json', 'EXCLUDED_RESETS.csv',
                'EVIDENCE_INVENTORY.json', 'NODE_MEMBERSHIP.json', 'INTEGRITY_RECEIPT.json')
BRANCHES = (
    {'run': 'runs/n8a_schedule_isolated_b10', 'config': 'configs/n8a_schedule_isolated.json',
     'recipe': '1000 updates, cosine over 4000'},
    {'run': 'runs/n8b_replicate_1000u_b10', 'config': 'configs/n8b_replicate_1000u.json',
     'recipe': '1000 updates, cosine over 1000'},
    {'run': 'runs/n8b_replicate_4000u_b10', 'config': 'configs/n8b_replicate_4000u.json',
     'recipe': '4000 updates, cosine over 4000'},
)
SOURCE_FILES = (
    'scripts/n6f_train_eval.py', 'scripts/n6c_batched_eval.py', 'scripts/n6_diffusion.py',
    'scripts/n6_chain.py', 'scripts/pf_evidence.py', 'scripts/pf1_ledger.py', 'scripts/pf2_paired.py',
    'scripts/pf3_contract.py', 'scripts/pf4_n7_matrix.py', 'scripts/write_bat_launchers.py',
    'scripts/n8_closure.py', 'configs/n8a_schedule_isolated.json', 'configs/n8b_replicate_1000u.json',
    'configs/n8b_replicate_4000u.json',
    'runs/n8a_schedule_isolated_b10/manifest.json', 'runs/n8b_replicate_1000u_b10/manifest.json',
    'runs/n8b_replicate_4000u_b10/manifest.json',
    'runs/student_campaign_20260910_095428_89133ce2/prepare/bundle.json',
    'runs/n6_coverage_diffusion/manifest.json',
    'reports/n8b_frozen_design_20260920/pf4/N8B_CONTRAST_MATRIX.json',
)


def check_train(run_dir: Path, node: dict, blockers: list, receipts: dict, inventory: dict) -> dict:
    directory = run_dir / node['id']
    terminal_path = directory / 'terminal.json'
    row = {'run': run_dir.name, 'node': node['id'], 'kind': 'train', 'arm': node['arm'],
           'seed': node['seed'], 'updates': node['updates'],
           'schedule_updates': node.get('schedule_updates'), 'planned': '', 'observed': '',
           'gate': '', 'valid': '', 'successes': '', 'unique_seeds': '', 'seed_window': '',
           'checkpoint': '', 'checkpoint_integrity': '', 'elapsed_s': '', 'validation_l1': '',
           'status': '', 'record_audit': '', 'excluded_resets': '', 'excluded_reset_seeds': ''}
    if not terminal_path.is_file():
        blockers.append(f'{run_dir.name}/{node["id"]}: no terminal.json')
        return row
    terminal = read_json(terminal_path)
    reached = terminal.get('updates', terminal.get('total_updates'))
    row['status'] = terminal.get('status')
    row['elapsed_s'] = terminal.get('elapsed')
    row['validation_l1'] = terminal.get('validation_l1')
    row['checkpoint'] = terminal.get('checkpoint')
    if terminal.get('status') != 'COMPLETE' or terminal.get('trained') is not True \
            or reached != node['updates']:
        blockers.append(f'{run_dir.name}/{node["id"]}: terminal is not a full completion '
                         f'(status={terminal.get("status")}, trained={terminal.get("trained")}, '
                         f'updates={reached})')
    if terminal.get('schedule_updates') != node.get('schedule_updates'):
        blockers.append(f'{run_dir.name}/{node["id"]}: terminal schedule_updates '
                        f'{terminal.get("schedule_updates")} != plan {node.get("schedule_updates")}')
    checkpoint = Path(terminal['checkpoint'])
    if not checkpoint.is_dir():
        blockers.append(f'{run_dir.name}/{node["id"]}: named checkpoint missing: {checkpoint}')
        return row
    receipt = verify_checkpoint_memo(checkpoint, receipts, blockers, f'{run_dir.name}/{node["id"]}')
    if receipt is None:
        return row
    if receipt['step'] != node['updates']:
        blockers.append(f'{run_dir.name}/{node["id"]}: checkpoint step {receipt["step"]} '
                        f'!= {node["updates"]}')
    row['checkpoint_integrity'] = 'PASS'
    inventory[str((run_dir.name, node['id']))] = {
        'kind': 'train', 'arm': node['arm'], 'seed': node['seed'], 'updates': node['updates'],
        'schedule_updates': node.get('schedule_updates'), 'checkpoint': str(checkpoint),
        'checkpoint_receipt_files': sorted(receipt['files']),
        'jobs': 'not applicable: a training node commits no episode records',
        'record_verification': 'not applicable',
        'checkpoint_verification': 'bytes re-hashed once per checkpoint directory (see receipts)',
        'files': {'terminal.json': artifact(directory / 'terminal.json'),
                  'manifest.json': artifact(directory / 'manifest.json'),
                  'heartbeat.json': artifact(directory / 'heartbeat.json'),
                  'elapsed.json': artifact(directory / 'elapsed.json'),
                  'checkpoint.json': artifact(checkpoint / 'checkpoint.json')}}
    return row


def verify_checkpoint_memo(checkpoint: Path, receipts: dict, blockers: list, label: str):
    """Re-read every file a checkpoint receipt names, once per directory per process.

    The ten N8 checkpoints are about 3.1 GB each and the same directory is verified by its training
    node and by the evaluation node that loaded it. Hashing it twice would double the only expensive
    read in this script for no additional evidence, so the receipt is memoised by resolved path and
    the caller records that the bytes were read rather than trusted.
    """
    key = str(checkpoint.resolve())
    if key in receipts:
        return receipts[key]
    try:
        receipt = verify_checkpoint(checkpoint)
    except (ValueError, OSError, KeyError) as exc:
        blockers.append(f'{label}: checkpoint integrity failed: {exc}')
        return None
    receipts[key] = receipt
    return receipt


def check_eval(run_dir: Path, node: dict, config: dict, blockers: list, receipts: dict,
               inventory: dict) -> dict:
    directory = run_dir / node['id']
    row = {'run': run_dir.name, 'node': node['id'], 'kind': 'eval', 'arm': node['arm'],
           'seed': node['seed'], 'updates': node['updates'],
           'schedule_updates': node.get('schedule_updates'), 'planned': '', 'observed': '',
           'gate': '', 'valid': '', 'successes': '', 'unique_seeds': '', 'seed_window': '',
           'checkpoint': '', 'checkpoint_integrity': '', 'elapsed_s': '', 'validation_l1': '',
           'status': '', 'record_audit': '', 'excluded_resets': '', 'excluded_reset_seeds': ''}
    gate_path = directory / 'gate.json'
    if not gate_path.is_file():
        blockers.append(f'{run_dir.name}/{node["id"]}: no gate.json')
        return row
    gate = read_json(gate_path)
    row['gate'] = gate.get('verdict')
    row['planned'] = gate.get('expected')
    row['observed'] = gate.get('observed')
    row['valid'] = gate.get('valid')
    row['successes'] = gate.get('successes')
    if gate.get('verdict') != 'PASS' or gate.get('observed') != config['eval_count'] \
            or gate.get('expected') != config['eval_count'] or gate.get('errors') \
            or gate.get('unexpected'):
        blockers.append(f'{run_dir.name}/{node["id"]}: gate is not a full-count PASS '
                        f'({gate.get("verdict")}, {gate.get("observed")}/{gate.get("expected")})')
    records = [read_json(p) for p in sorted((directory / 'episodes').glob('*.json'))]
    if len(records) != config['eval_count']:
        blockers.append(f'{run_dir.name}/{node["id"]}: {len(records)} episode files on disk, '
                        f'gate says {gate.get("observed")}')
    seeds = [r['seed'] for r in records]
    base, count = config['eval_seed_base'], config['eval_count']
    row['unique_seeds'] = len(set(seeds))
    row['seed_window'] = f'{base}-{base + count - 1}'
    if sorted(seeds) != list(range(base, base + count)):
        blockers.append(f'{run_dir.name}/{node["id"]}: reset seeds are not the registered window')
    conditions = {r['condition'] for r in records}
    if conditions != {config['condition']}:
        blockers.append(f'{run_dir.name}/{node["id"]}: conditions {sorted(conditions)} '
                        f'!= {config["condition"]}')
    valid = sum(1 for r in records if r.get('valid'))
    successes = sum(1 for r in records if r.get('valid') and r.get('success'))
    if valid != gate.get('valid') or successes != gate.get('successes'):
        blockers.append(f'{run_dir.name}/{node["id"]}: episodes {valid} valid/{successes} successes '
                        f'!= gate {gate.get("valid")}/{gate.get("successes")}')
    node_manifest = read_json(directory / 'manifest.json')
    row['checkpoint'] = node_manifest.get('checkpoint')
    train_terminal = run_dir / node['depends'] / 'terminal.json'
    trained = read_json(train_terminal).get('checkpoint') if train_terminal.is_file() else None

    def resolved(value):
        path = Path(str(value))
        return (path if path.is_absolute() else ROOT / path).resolve()

    if trained is None or resolved(node_manifest.get('checkpoint')) != resolved(trained):
        blockers.append(f'{run_dir.name}/{node["id"]}: evaluated checkpoint is not the one the '
                        'training terminal recorded')
    receipt = verify_checkpoint_memo(inside(ROOT, node_manifest['checkpoint']), receipts, blockers,
                                     f'{run_dir.name}/{node["id"]}')
    if receipt is None:
        return row
    if receipt['files']['model.safetensors'] != node_manifest.get('checkpoint_hash'):
        blockers.append(f'{run_dir.name}/{node["id"]}: checkpoint_hash no longer matches the '
                        'weights the gate ran against')
    row['checkpoint_integrity'] = 'PASS'
    row['valid_set'] = sorted(r['seed'] for r in records if r.get('valid'))
    excluded = sorted(r['seed'] for r in records if not r.get('valid'))
    if int(gate.get('valid') or 0) + len(excluded) != len(records):
        blockers.append(f'{run_dir.name}/{node["id"]}: the gate counts {gate.get("valid")} valid and '
                        f'{len(excluded)} excluded resets do not partition the {len(records)} '
                        'committed episodes, so the exclusion ledger and the gate disagree')
    row['excluded_resets'] = len(excluded)
    row['excluded_reset_seeds'] = ' '.join(str(s) for s in excluded)
    row['status'] = 'PASS'
    row['record_audit'] = audit_records(run_dir, node, directory, gate, records, blockers, inventory,
                                        base, count, excluded, valid, successes)
    return row


def audit_records(run_dir, node, directory, gate, records, blockers, inventory, base, count,
                  excluded, valid, successes) -> str:
    """Re-open every committed episode through the shared record verifier, and say what it proved.

    spatial.workflow.load_record is the same gate the campaign used to decide PASS, so this is not a
    second opinion about the statistics: it re-derives the job identity hash from the frozen
    `jobs.json`, compares the record's own metadata to that job, hashes the trace file against the
    recorded fingerprint, checks the trace array shapes against the recorded step count, and reports
    any episode file no job asked for. The gate verdict itself is recomputed from those records and
    must reproduce the counts printed beside it.
    """
    jobs_path = directory / 'jobs.json'
    if not jobs_path.is_file():
        blockers.append(f'{run_dir.name}/{node["id"]}: no jobs.json, record identity cannot be '
                        're-derived')
        return 'NOT VERIFIED'
    jobs = read_json(jobs_path)
    recomputed = digest(jobs)
    for source, value in (('gate', gate.get('jobs_hash')), ('manifest',
                                                            read_json(directory / 'manifest.json')
                                                            .get('jobs_hash'))):
        if value != recomputed:
            blockers.append(f'{run_dir.name}/{node["id"]}: {source} jobs_hash {value} != recomputed '
                            f'{recomputed}')
    if len({j['key'] for j in jobs}) != len(jobs):
        blockers.append(f'{run_dir.name}/{node["id"]}: jobs.json holds duplicate job keys')
    if len({j['seed'] for j in jobs}) != len(jobs):
        blockers.append(f'{run_dir.name}/{node["id"]}: jobs.json holds duplicate reset seeds')
    audit = verify_records(directory, jobs)
    for error in audit['errors']:
        blockers.append(f'{run_dir.name}/{node["id"]}: record verification failed for '
                        f'{error["key"]}: {error["error"]}')
    for extra in audit['unexpected']:
        blockers.append(f'{run_dir.name}/{node["id"]}: episode {extra} was committed by no job')
    if audit['verdict'] != 'PASS':
        return f'FAIL ({len(audit["errors"])} errors, {len(audit["unexpected"])} unexpected)'
    if audit['expected'] != count or audit['observed'] != count:
        blockers.append(f'{run_dir.name}/{node["id"]}: verifier saw {audit["observed"]} of '
                        f'{audit["expected"]} jobs, registered count {count}')
    for field, value in (('valid', valid), ('successes', successes)):
        if audit.get(field) != value:
            blockers.append(f'{run_dir.name}/{node["id"]}: verifier {field} {audit.get(field)} '
                            f'!= the {value} counted from the episode files')
    inventory[str((run_dir.name, node['id']))] = node_evidence(run_dir, node, directory, gate, jobs,
                                                               base, count, excluded, valid)
    return f'FULL ({audit["observed"]} records, {audit["expected"]} jobs)'


def node_evidence(run_dir, node, directory, gate, jobs, base, count, excluded, valid) -> dict:
    """One node's evidence set: which files hold it, how big each is, and what was verified."""
    analysis = Path(str(gate.get('analysis', '')))
    files = {'gate.json': directory / 'gate.json', 'manifest.json': directory / 'manifest.json',
             'jobs.json': directory / 'jobs.json', 'elapsed.json': directory / 'elapsed.json',
             'progress.json': directory / 'progress.json',
             'terminal.json': directory / 'terminal.json'}
    listed = {name: artifact(path) for name, path in sorted(files.items())}
    listed['episodes'] = {'files': len(list((directory / 'episodes').glob('*.json'))),
                          'bytes': sum(p.stat().st_size for p in (directory / 'episodes').glob('*.json'))}
    traces = sorted((directory / 'traces').glob('*.npz'))
    listed['traces'] = {'files': len(traces), 'bytes': sum(p.stat().st_size for p in traces),
                        'checksums_verified': 'every trace re-hashed against its record'}
    listed['gate_referenced_analysis'] = {
        'path': str(analysis), 'present': analysis.is_dir(),
        'episodes_csv': artifact(analysis / 'episodes.csv'),
        'summary_csv': artifact(analysis / 'summary.csv'),
        'report_md': artifact(analysis / 'report.md'),
        'note': 'the analysis directory the gate names, produced by the evaluator at gate time. It is '
                'a rendering of the episode records, not an independent measurement, so the ledger '
                'records its identity but reconciles counts from the records themselves.'}
    return {'kind': node['kind'], 'arm': node['arm'], 'seed': node['seed'],
            'updates': node['updates'], 'schedule_updates': node.get('schedule_updates'),
            'checkpoint': node.get('checkpoint') or gate.get('checkpoint'),
            'jobs': len(jobs), 'reset_window': f'{base}-{base + count - 1}',
            'valid': valid, 'excluded_reset_seeds': excluded,
            'record_verification': 'full: job identity, record metadata, trace sha256, trace arrays',
            'checkpoint_verification': 'bytes re-hashed once per checkpoint directory (see receipts)',
            'files': listed}


def artifact(path: Path):
    if not path.is_file():
        return {'present': False}
    return {'present': True, 'bytes': path.stat().st_size, 'sha256': file_hash(path)}


def expected_membership(config: dict) -> list:
    """The cells the frozen configuration registers, without reading the plan that claims them."""
    return [{'arm': arm, 'seed': seed, 'updates': config['updates'],
             'schedule_updates': config.get('schedule_updates') or config['updates']}
            for arm in config['arms'] for seed in config['seeds']]


def check_membership(branch: dict, manifest: dict, config: dict, run_dir: Path,
                     blockers: list) -> dict:
    """Reconcile plan, configuration, run terminal and the directories on disk.

    E0 of this ledger iterated `manifest['plan']` and reported whatever it found, so a plan that had
    quietly lost a cell produced a complete-looking ledger of the survivors. Membership is now derived
    from the frozen configuration independently of the plan, then compared with the plan, with the
    run's own terminal summary, and with the node directories that exist.
    """
    plan = manifest['plan']
    wanted = expected_membership(config)
    ids = [node['id'] for node in plan]
    if len(ids) != len(set(ids)):
        blockers.append(f'{run_dir.name}: the plan registers duplicate node ids')
    trains = [n for n in plan if n['kind'] == 'train']
    evals = [n for n in plan if n['kind'] == 'eval']
    if len(trains) + len(evals) != len(plan):
        blockers.append(f'{run_dir.name}: the plan holds a node that is neither train nor eval')
    for kind, nodes in (('train', trains), ('eval', evals)):
        if len(nodes) != len(wanted):
            blockers.append(f'{run_dir.name}: the plan registers {len(nodes)} {kind} nodes, the '
                            f'frozen configuration registers {len(wanted)} (arms x seeds)')
    seen = {(n['kind'], n['arm'], n['seed']): n for n in plan}
    for cell in wanted:
        for kind in ('train', 'eval'):
            node = seen.get((kind, cell['arm'], cell['seed']))
            if node is None:
                blockers.append(f'{run_dir.name}: the plan has no {kind} node for arm '
                                f'{cell["arm"]} seed {cell["seed"]}')
                continue
            for field in ('updates', 'schedule_updates'):
                if node.get(field) != cell[field]:
                    blockers.append(f'{run_dir.name}/{node["id"]}: plan {field} '
                                    f'{node.get(field)} != configuration {cell[field]}')
    for node in evals:
        if node.get('depends') not in set(n['id'] for n in trains):
            blockers.append(f'{run_dir.name}/{node["id"]}: depends on {node.get("depends")!r}, '
                            'which the plan does not register as a training node')
    on_disk = {p.name for p in run_dir.iterdir()
               if p.is_dir() and ((p / 'gate.json').is_file() or (p / 'episodes').is_dir()
                                  or (p / 'terminal.json').is_file())}
    for extra in sorted(on_disk - set(ids)):
        blockers.append(f'{run_dir.name}/{extra}: node directory holds evidence but the plan does '
                        'not register it')
    for absent in sorted(set(ids) - on_disk):
        blockers.append(f'{run_dir.name}/{absent}: the plan registers it and no node directory exists')
    terminal_path = run_dir / 'terminal.json'
    terminal = read_json(terminal_path) if terminal_path.is_file() else {}
    summary = {'terminal_present': terminal_path.is_file(), 'status': terminal.get('status'),
               'planned_nodes': len(plan), 'train_nodes': len(trains), 'eval_nodes': len(evals),
               'node_directories': len(on_disk), 'terminal': terminal,
               'config_arms': config['arms'], 'config_seeds': config['seeds'],
               'expected_cells': wanted}
    if terminal.get('status') != 'COMPLETE':
        blockers.append(f'{run_dir.name}: run terminal is {terminal.get("status")!r}, not COMPLETE')
    for field, value in (('nodes', len(plan)), ('trains', len(trains)), ('evals', len(evals))):
        if terminal.get(field) != value:
            blockers.append(f'{run_dir.name}: terminal {field}={terminal.get(field)} != {value} '
                            'derived from the plan')
    for field, derived in (('complete', len(plan)), ('trains_complete', len(trains)),
                           ('evals_complete', len(evals))):
        if terminal.get(field) != derived:
            blockers.append(f'{run_dir.name}: terminal {field}={terminal.get(field)} != {derived} '
                            'derived from the plan')
    if terminal.get('eval_count') != config['eval_count']:
        blockers.append(f'{run_dir.name}: terminal eval_count {terminal.get("eval_count")} != '
                        f'configuration {config["eval_count"]}')
    if terminal.get('updates') != config['updates']:
        blockers.append(f'{run_dir.name}: terminal updates {terminal.get("updates")} != '
                        f'configuration {config["updates"]}')
    expected_episodes = config['eval_count'] * len(evals)
    if terminal.get('episodes_planned') != expected_episodes:
        blockers.append(f'{run_dir.name}: terminal episodes_planned '
                        f'{terminal.get("episodes_planned")} != {expected_episodes} implied by '
                        f'{len(evals)} eval nodes x {config["eval_count"]} episodes')
    return summary


def check_run(branch: dict, blockers: list, receipts: dict, inventory: dict) -> tuple:
    run_dir = inside(ROOT, branch['run'])
    manifest = read_json(run_dir / 'manifest.json')
    config = read_json(inside(ROOT, branch['config']))
    if manifest['config'] != config:
        blockers.append(f'{run_dir.name}: frozen manifest config no longer equals '
                        f'{branch["config"]}')
    if 'bundle_hash' in manifest and file_hash(inside(ROOT, config['bundle'])) != manifest['bundle_hash']:
        blockers.append(f'{run_dir.name}: demonstration bundle hash changed')
    if 'frozen_manifest_hash' in manifest and \
            file_hash(inside(ROOT, config['frozen_manifest'])) != manifest['frozen_manifest_hash']:
        blockers.append(f'{run_dir.name}: frozen member-split manifest hash changed')
    membership = check_membership(branch, manifest, config, run_dir, blockers)
    rows = []
    for node in manifest['plan']:
        if node['kind'] == 'train':
            rows.append(check_train(run_dir, node, blockers, receipts, inventory))
        else:
            rows.append(check_eval(run_dir, node, config, blockers, receipts, inventory))
    return rows, membership


def pair_intersections(rows: list) -> dict:
    """Within-seed valid-set intersections between the two N8B recipes (E0 step 3)."""
    by_seed = {}
    for row in rows:
        if row['kind'] == 'eval' and row.get('valid_set') and 'n8b' in row['run']:
            by_seed.setdefault(row['seed'], {})[row['updates']] = set(row['valid_set'])
    out = {}
    for seed, recipes in sorted(by_seed.items()):
        if len(recipes) == 2:
            out[seed] = {'valid_1000': len(recipes[1000]), 'valid_4000': len(recipes[4000]),
                         'shared_valid': len(recipes[1000] & recipes[4000])}
    return out



def source_hashes() -> tuple:
    """Hash the registered analysis sources, and name any that is no longer there.

    An absent file used to be dropped from the dict silently, so a package could record provenance
    for twenty files while nineteen existed and nothing on disk said so.
    """
    files, missing = {}, []
    for name in SOURCE_FILES:
        path = ROOT / name
        if not path.is_file():
            missing.append(name)
            continue
        files[name] = {'sha256': file_hash(path), 'size': path.stat().st_size}
    code = read_json(ROOT / 'runs/n8b_replicate_4000u_b10/manifest.json')['code']
    return {'files': files, 'missing': missing, 'run_code_fingerprint': code,
            'note': 'the run code fingerprint covers src/**/*.py and scripts/*.ps1 only; analysis '
                    'scripts are hashed here because they are not part of it. This is a list of the '
                    'analysis sources, not a hash of every evidence file: the per-node evidence set '
                    'is inventoried with its own sizes and digests in EVIDENCE_INVENTORY.json'}, missing


def exclusions(rows: list) -> list:
    """Every reset seed this ledger excluded, by node - the ledger the prose promised to point at."""
    out = []
    for row in rows:
        if row['kind'] != 'eval':
            continue
        seeds = [int(s) for s in str(row['excluded_reset_seeds']).split() if s]
        out.append({'run': row['run'], 'node': row['node'], 'arm': row['arm'], 'seed': row['seed'],
                    'updates': row['updates'], 'condition': 'home',
                    'planned': row['planned'], 'valid': row['valid'],
                    'excluded_count': len(seeds), 'excluded_reset_seeds': ' '.join(map(str, seeds)),
                    'reason': 'initial state already satisfied the success predicate, so the episode '
                              'is excluded from the valid denominator by the registered rule'})
    return out


def integrity_receipt(rows: list, receipts: dict, membership: dict, blockers: list) -> dict:
    evals = [r for r in rows if r['kind'] == 'eval']
    audits = [r['record_audit'] for r in evals]
    full = [a for a in audits if a.startswith('FULL')]
    return {
        'generated': dt.datetime.now().astimezone().isoformat(timespec='seconds'),
        'blockers': blockers,
        'nodes_reconciled': len(rows), 'eval_nodes': len(evals), 'train_nodes': len(rows) - len(evals),
        'episodes_committed': sum(int(r['planned'] or 0) for r in evals),
        'episodes_valid': sum(int(r['valid'] or 0) for r in evals),
        'episodes_excluded': sum(int(r['excluded_resets'] or 0) for r in evals),
        'record_audit': {
            'coverage': 'full' if len(full) == len(evals) else 'partial',
            'eval_nodes_fully_verified': len(full),
            'per_node': {f"{r['run']}/{r['node']}": r['record_audit'] for r in evals},
            'what_each_record_was_checked_against': [
                'the job identity hash recomputed from jobs.json (digest of the frozen job)',
                'the record metadata against that job: variant, condition id, kind, delta, seed, repeat',
                'the trace file sha256 against the recorded trace_sha256',
                'the trace array shapes and predicate agreement against the recorded step count',
                'the recomputed gate counts against gate.json, and episode files no job asked for'],
            'not_verified': [
                'replay: no rollout was re-executed, so this cannot show the arrays are what the '
                'simulator would produce again, only that the files are self-consistent',
                'the policy noise stream, which stays NOT REPLAY-VERIFIED (see '
                'METHODS_AND_CORRECTIONS.md)',
                'velocities or a full simulator-state identity: the traces record poses, not the whole '
                'state, and the initial-state comparison of paired cells is sampled, not exhaustive']},
        'checkpoint_audit': {
            'distinct_checkpoint_directories': len(receipts),
            'bytes_re_read': 'every file each checkpoint receipt names, once per directory',
            'directories': sorted(str(Path(p).parent.parent.name) + '/' + Path(p).name
                                  for p in receipts),
            'cost_note': 'the ten N8 checkpoints are about 3.1 GB each; the same directory is verified '
                         'by its training node and by the node that evaluated it, so the receipt is '
                         'memoised rather than recomputed'},
        'membership': membership,
        'source_provenance_scope': 'the analysis sources named in SOURCE_HASHES.json plus the '
                                   'per-node files in EVIDENCE_INVENTORY.json; not a hash of every '
                                   'byte under runs/',
        'verdict': 'PASS' if not blockers else 'FAIL'}


def main() -> int:
    parser = argparse.ArgumentParser(description='N8 closure ledger')
    parser.add_argument('--package', default=str(PACKAGE))
    args = parser.parse_args()
    package = Path(args.package)
    package = package if package.is_absolute() else ROOT / package
    if not package.resolve().is_relative_to(ROOT.resolve()):
        raise SystemExit(f'refusing to write outside the project: {package}')

    blockers, rows, receipts, inventory, membership = [], [], {}, {}, {}
    for branch in BRANCHES:
        branch_rows, branch_membership = check_run(branch, blockers, receipts, inventory)
        rows.extend(branch_rows)
        membership[Path(branch['run']).name] = branch_membership
    hashes, missing = source_hashes()
    if missing:
        blockers.extend(f'SOURCE_HASHES names a registered source that is not on disk: {name}'
                        for name in missing)
    pairs = pair_intersections(rows)
    by_seed = pairs
    ledger_rows = []
    for row in rows:
        clean = {k: v for k, v in row.items() if k != 'valid_set'}
        shared = by_seed.get(row['seed'], {}) if row['kind'] == 'eval' else {}
        ledger_rows.append({**clean, 'shared_valid_with_paired_recipe': shared.get('shared_valid', '')})
    print(f'{len(rows)} registered nodes reconciled; {len(receipts)} distinct checkpoints re-hashed; '
          f'{len(blockers)} blockers')
    for line in blockers:
        print('  BLOCKER', line)
    if blockers:
        print('nothing written: reconcile the blockers first')
        return 1
    paths = [package / name for name in LEDGER_FILES]
    for path in paths:
        if path.exists():
            print(f'nothing written: {path} already exists (packages are write-once)')
            return 1
    package.mkdir(parents=True, exist_ok=True)
    ev.write_csv(package / 'CELL_COMPLETENESS.csv', ledger_rows, list(ledger_rows[0].keys()))
    excluded = exclusions(rows)
    ev.write_csv(package / 'EXCLUDED_RESETS.csv', excluded, list(excluded[0].keys()))
    hashes['generated'] = dt.datetime.now().astimezone().isoformat(timespec='seconds')
    hashes['pair_valid_set_intersections'] = pairs
    hashes['blockers'] = blockers
    ev.write_json(package / 'SOURCE_HASHES.json', hashes)
    ev.write_json(package / 'EVIDENCE_INVENTORY.json',
                  {'generated': hashes['generated'], 'nodes': inventory,
                   'scope': 'one entry per registered node: the files that hold its evidence, their '
                            'sizes and digests, and what this ledger verified about them'})
    ev.write_json(package / 'NODE_MEMBERSHIP.json', membership)
    ev.write_json(package / 'INTEGRITY_RECEIPT.json',
                  integrity_receipt(rows, receipts, membership, blockers))
    for path in paths:
        print(f'  wrote {path.relative_to(ROOT)}')
    print('pair valid-set intersections:', json.dumps(pairs))
    print('excluded reset seeds:', json.dumps(
        {f"{e['run']}/{e['node']}": e['excluded_reset_seeds'] for e in excluded}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

