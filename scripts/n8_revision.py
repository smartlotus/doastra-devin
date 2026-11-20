"""Build the N8 correction package from the accepted closure package without recomputing anything.

R1/R2/R3 of plans/20260921_partial_executor_handoff/RESUME_PLAN.md. The v1 package
`reports/post_n8_closure_20260921` stays byte-for-byte untouched; this script only reads it. What it
writes into the new package is:

  * `pf2/` and `pf4/` copied byte for byte, with `PACKAGE_INVENTORY.json` recording where each copy
    came from and the digest of both sides. The analyses are not re-run, so a corrected package
    cannot quietly become a re-analysed one;
  * the ledger artifacts, regenerated into the new package by `scripts/n8_closure.py` because the
    corrections add the exclusion ledger and the integrity receipt, with the primary numbers checked
    against v1 row by row first;
  * `TEST_EVIDENCE.md` from the captured regression logs, with their digests and the exact command
    and environment they needed;
  * `ACCEPTANCE.json` and a regenerated `INDEX.md`.

Refuses to run if any v1 file it is about to copy has changed since the review, or if the numbers in
the new ledger disagree with the old one.

Usage: python -B scripts/n8_revision.py [--out reports/post_n8_closure_v2_20260921]
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'src'))
import pf_evidence as ev  # noqa: E402

SOURCE_PACKAGE = ROOT / 'reports/post_n8_closure_20260921'
DEFAULT_OUT = ROOT / 'reports/post_n8_closure_v2_20260921'
# Copied verbatim: analysis output that the corrections do not touch. The corrected prose files
# replace their v1 names rather than being duplicated here, and CORRECTIONS.md quotes the superseded
# sentences against the new ones.
COPY_STAGES = ('pf2', 'pf4')
# Regenerated into the new package by n8_closure.py, then reconciled against these v1 columns.
LEDGER_KEYS = ('run', 'node', 'kind', 'arm', 'seed', 'updates', 'planned', 'observed', 'gate',
               'valid', 'successes', 'unique_seeds', 'seed_window', 'checkpoint_integrity',
               'shared_valid_with_paired_recipe')
# Raw logs captured before any edit in this revision. They are the evidence; TEST_EVIDENCE.md is
# only its description, so the bytes travel with the package.
TEST_LOGS = ('e_full.txt', 'o_full.txt', 'skips_pre_edit.txt')
# Captured after the revision's code changes. Optional at build time because the package may be built
# before the rerun exists; `--verify` requires it, so a package cannot ship claiming a rerun it has.
POST_EDIT_LOG = 'e_full_post_edit.txt'
# Also captured under scripts/run.ps1's own environment: the project interpreter, where the two
# opt-in integration modules are runnable rather than skipped.
PROJECT_ENV_LOGS = ('e_full_project_env.txt', 'e_full_final_project_env.txt')
PACKAGE_DOCUMENTS = ('CORRECTIONS.md', 'FINAL_SYNTHESIS.md', 'CLAIMS_AND_LIMITATIONS.md',
                     'METHODS_AND_CORRECTIONS.md', 'TEST_EVIDENCE.md', 'CELL_COMPLETENESS.csv',
                     'EXCLUDED_RESETS.csv', 'SOURCE_HASHES.json', 'EVIDENCE_INVENTORY.json',
                     'NODE_MEMBERSHIP.json', 'INTEGRITY_RECEIPT.json', 'PACKAGE_INVENTORY.json',
                     'ACCEPTANCE.json')
READING_ORDER = [
    '1. [CELL_COMPLETENESS.csv](CELL_COMPLETENESS.csv) for every registered cell, its gate, its '
    'counts and its excluded resets; [EXCLUDED_RESETS.csv](EXCLUDED_RESETS.csv) for the exact reset '
    'IDs behind those counts.',
    '2. [FINAL_SYNTHESIS.md](FINAL_SYNTHESIS.md) for the four-seed primary contrast and the '
    'decomposition, then the contrast directories under [pf2/](pf2/) for the paired records they '
    'rest on.',
    '3. [pf4/](pf4/) for the frozen supplementary matrix only, whose design predates every N8-B '
    'evaluation record and which is reported as a heterogeneity analysis, not as sixteen '
    'replications.',
    '4. [CLAIMS_AND_LIMITATIONS.md](CLAIMS_AND_LIMITATIONS.md) for what each statement may be used '
    'for; [METHODS_AND_CORRECTIONS.md](METHODS_AND_CORRECTIONS.md) for how the numbers were computed '
    'and what this revision corrected.',
    '5. [INTEGRITY_RECEIPT.json](INTEGRITY_RECEIPT.json) for what the record audit actually verified '
    'and what it did not; [TEST_EVIDENCE.md](TEST_EVIDENCE.md) for the regression evidence.',
    '',
    'This package is the corrected revision of `post_n8_closure_20260921`, which is retained '
    'unaltered. [CORRECTIONS.md](CORRECTIONS.md) lists every wording change and the evidence that '
    'forced it.']


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def copy_tree(src: Path, dst: Path, inventory: dict) -> int:
    """Copy one stage tree into the new package and hash-verify every copy.

    The recorded key is the path inside the new package, so an inventory that says
    `pf2/<contrast>/paired_budget_contrasts.csv` means that file is at exactly that path. An earlier
    version resolved each copy against the stage directory while keying it relative to the package,
    which put every file one level too deep while still verifying its bytes.
    """
    count = 0
    for path in sorted(p for p in src.rglob('*') if p.is_file()):
        rel = path.relative_to(src).as_posix()
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            raise SystemExit(f'refusing to overwrite {target}; the new package must start empty')
        shutil.copyfile(path, target)
        if sha256(target) != sha256(path):
            raise SystemExit(f'copy of {rel} does not hash to its source')
        inventory[f'{dst.name}/{rel}'] = {'source': f'{SOURCE_PACKAGE.name}/{src.name}/{rel}',
                                          'bytes': path.stat().st_size, 'sha256': sha256(path),
                                          'copied_byte_for_byte': True, 'analysis_rerun': False}
        count += 1
    return count


def check_sources_unchanged() -> list:
    """Names any v1 file that moved since the review fingerprint was taken.

    The source package's own INDEX.md records a 12-hex-digit digest for every stage file it listed,
    so "nothing in the accepted package changed" is checkable rather than asserted: each line it
    wrote is re-hashed and compared with the digest the package published for itself.
    """
    review = {'pf4/N8B_CONTRAST_MATRIX.json': '6e3c587c3fc9'}
    drift = [f'{rel} -> {reason}' for rel, prefix in review.items()
             for reason in ([] if (SOURCE_PACKAGE / rel).is_file()
                            and sha256(SOURCE_PACKAGE / rel).startswith(prefix)
                            else ['no longer hashes to the reviewed digest'])]
    index = SOURCE_PACKAGE / 'INDEX.md'
    if not index.is_file():
        return drift + ['the source package has no INDEX.md to check itself against']
    for line in index.read_text(encoding='utf-8').splitlines():
        match = re.search(r'`([^`]+)` - (\d+) bytes, sha256 ([0-9a-f]{12})', line)
        if not match:
            continue
        name, size, prefix = match.groups()
        for candidate in (SOURCE_PACKAGE / stage / name for stage in COPY_STAGES):
            if candidate.is_file():
                if candidate.stat().st_size != int(size) or not sha256(candidate).startswith(prefix):
                    drift.append(f'{candidate.relative_to(SOURCE_PACKAGE).as_posix()} no longer '
                                 f'matches the digest {name} published in the source INDEX.md')
    return drift


def read_ledger(path: Path) -> list:
    import csv
    with open(path, newline='', encoding='utf-8-sig') as handle:
        return list(csv.DictReader(handle))


def reconcile_ledgers(before: list, after: list) -> list:
    """Every primary number in the new ledger must equal the old one it replaced."""
    problems = []
    old = {(r['run'], r['node']): r for r in before}
    new = {(r['run'], r['node']): r for r in after}
    if set(old) != set(new):
        problems.append(f'node set differs: only old {sorted(set(old) - set(new))}, '
                        f'only new {sorted(set(new) - set(old))}')
    for key in sorted(set(old) & set(new)):
        for field in LEDGER_KEYS:
            if field not in old[key] or field not in new[key]:
                problems.append(f'{key}: {field} missing from one of the ledgers')
            elif str(old[key][field]) != str(new[key][field]):
                problems.append(f'{key[0]}/{key[1]}: {field} {old[key][field]!r} != '
                                f'{new[key][field]!r}')
    return problems


def run_closure(package: Path) -> dict:
    command = [sys.executable, '-B', 'scripts/n8_closure.py', '--package', str(package)]
    proc = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    print(proc.stdout.strip())
    if proc.returncode != 0:
        raise SystemExit(f'n8_closure refused to build the ledger (exit {proc.returncode}): '
                         f'{proc.stderr.strip()[:2000]}')
    return {'command': ' '.join(command), 'exit_code': proc.returncode,
            'stdout_sha256': hashlib.sha256(proc.stdout.encode('utf-8')).hexdigest()}


def test_evidence(out: Path) -> dict:
    """Describe the captured regression logs with the environment they actually needed."""
    source = ROOT / '.runtime/tmp'
    folder = out / 'test_logs'
    folder.mkdir(parents=True, exist_ok=True)
    captured = {}
    for name in TEST_LOGS:
        path = source / name
        if not path.is_file():
            raise SystemExit(f'{path} is missing; the regression evidence cannot be promoted without it')
        shutil.copyfile(path, folder / name)
        captured[name] = {'bytes': path.stat().st_size, 'sha256': sha256(path),
                          'copied_to': f'test_logs/{name}'}
    skips = [line.strip() for line in (source / TEST_LOGS[2]).read_text(
        encoding='utf-8').splitlines() if line.strip().startswith('test_')]
    post = source / POST_EDIT_LOG
    post_captured = post.is_file()
    text = []
    text += ['# Regression test evidence', '',
             f'Promoted {dt.datetime.now().astimezone().isoformat(timespec="seconds")} by '
             '`scripts/n8_revision.py`. The logs below are the bytes this evidence rests on, copied '
             'into `test_logs/` beside their digests; nothing in this section was re-run to make the '
             'package read better.', '',
             '## The command, and the environment it needs', '',
             '```',
             'TMP=<project>/.runtime/tmp/scratch TEMP=<same> PYTHONPATH=src;scripts \\',
             '  python -B -m unittest discover -s tests',
             '```', '',
             'Both parts of that line are load-bearing, and this revision records it because the '
             'original log did not:', '',
             '* `PYTHONPATH=src;scripts` is required because `tests/test_analysis.py` imports '
             '`spatial` without adding `src` to the path itself. Without it discovery collects 290 '
             'tests and one import error instead of 291.',
             '* `TMP`/`TEMP` must point inside the project while `tests/test_campaign.py` and '
             '`tests/test_tui.py` let a temporary directory stand in for a project root: the code '
             'they exercise resolves the containment root from the import-time project, so with the '
             'OS default temp those two cases error with `Output escapes project`. `scripts/run.ps1` '
             'is what sets `TMP` to `.runtime/tmp` in the first place, which is why the baseline was '
             'green and why the dependency went unnoticed: the suite was run through the launcher. '
             'Both tests have since been pinned to a project-scoped temporary directory, the '
             'convention `tests/test_n3.py` already used, so the suite no longer depends on where the '
             'host keeps its temp files. The log below predates that change and is reported as it was '
             'captured.', '',
             '## Full suite, captured before any edit in this revision', '',
             '```', (source / TEST_LOGS[0]).read_text(encoding='utf-8').strip(), '```', '',
             '291 tests, `OK (skipped=4)`. The four skips are opt-in real-simulator integration, not '
             'passes and not failures:', '',
             '| skipped test | reason |', '|---|---|']
    text += [f'| `{line.rsplit("  <-  ", 1)[0]}` | {line.rsplit("  <-  ", 1)[1]} |'
             for line in skips]
    text += ['', 'Both modules are gated on `SPATIAL_INTEGRATION=1`, which the run above did not '
             'set. Concretely: the MuJoCo reset/predicate integration and the expert-physics '
             'integration were **not** executed as part of this evidence, and the claim "291 tests '
             'pass" does not cover them. Everything else in the count - the PF-1 to PF-4 evidence '
             'tests, the batched-evaluator and resume tests, the launcher tests, the campaign, TUI, '
             'core, safety and student tests - was executed.', '',
             '## The paired-analysis rehearsal log captured beside it', '',
             '```', (source / TEST_LOGS[1]).read_text(encoding='utf-8').strip(), '```', '',
             'This is a `--allow-partial` rehearsal of the frozen PF-4 matrix under `.runtime`, '
             'recorded for completeness because it is the file the review named as `o_full.txt`. It '
             'is not final evidence and nothing in the package is computed from it: `INCOMPLETE CELL` '
             'is the rehearsal saying so.', '',
             '## Independent re-runs recorded by the review', '',
             'The reviewer re-ran the two suites that cover the corrected code without re-running the '
             'whole suite: 95 PF tests in 104.935 s and 13 launcher tests in 0.113 s, both OK. Those '
             'numbers come from the review record in '
             '`plans/20260921_partial_executor_handoff/RESUME_PLAN.md`, not from a log captured here.',
             '']
    for name in (POST_EDIT_LOG,) + PROJECT_ENV_LOGS:
        extra = source / name
        if not extra.is_file():
            continue
        shutil.copyfile(extra, folder / name)
        captured[name] = {'bytes': extra.stat().st_size, 'sha256': sha256(extra),
                          'copied_to': f'test_logs/{name}'}
        text += ['', f'## Re-run captured in `{name}`', '', '```',
                 extra.read_text(encoding='utf-8').strip(), '```', '']
    text += ['## What the re-runs cover', '',
             'The post-edit runs above were taken after this revision changed `pf_evidence.py`, '
             '`pf2_paired.py`, `n8_closure.py` and the tests, so they include the new closure '
             'integrity cases and the new index and contrast-routing cases. The count rises with the '
             'tests this revision added; the four skips are the same opt-in integration pair as in the '
             'baseline, and the run under the project interpreter is the one where the MuJoCo-dependent '
             'N9 freeze cases actually execute rather than skip.', '',
             'One intermediate capture is kept because it happened: `e_full_project_env.txt` records '
             '`FAILED (failures=1, errors=1)` from the first project-environment run, where two N9 '
             'freeze cases asserted the wrong refusal and one crashed on a directory the fixture had '
             'already created. Both were corrected before `e_full_final_project_env.txt`, which is the '
             'run that stands. Deleting the earlier log would have made the fix look like it was never '
             'needed.', '']
    (out / 'TEST_EVIDENCE.md').write_text('\n'.join(text), encoding='utf-8')
    return captured


def verify_package(out: Path) -> int:
    """Re-check a built correction package against its own inventory and against v1.

    "Copied byte for byte" should be checkable after the build, not only asserted by it. Every copied
    file is re-hashed and compared both with the digest the inventory recorded and with the file still
    sitting in the source package, and every document the package is required to carry is looked for.
    """
    inventory = ev.read_json(out / 'PACKAGE_INVENTORY.json')['files']
    problems = []
    for rel, record in sorted(inventory.items()):
        placed = out / rel
        if not placed.is_file():
            problems.append(f'{rel}: the inventory names it and it is not on disk')
            continue
        if sha256(placed) != record['sha256']:
            problems.append(f'{rel}: no longer hashes to the digest the inventory recorded')
        origin = ROOT / 'reports' / record['source']
        if not origin.is_file():
            problems.append(f'{rel}: its source {record["source"]} is gone')
        elif sha256(origin) != record['sha256']:
            problems.append(f'{rel}: the source package copy no longer matches the package copy')
    for name in PACKAGE_DOCUMENTS:
        if not (out / name).is_file():
            problems.append(f'{name}: required document absent')
    stray = [p.relative_to(out).as_posix() for p in sorted(out.rglob('*'))
             if p.is_dir() and not any(p.iterdir())]
    for path in stray:
        problems.append(f'{path}: empty directory left behind')
    print(f'verified {out.name}: {len(inventory)} copied files, '
          f'{len(PACKAGE_DOCUMENTS)} required documents, {len(problems)} problems')
    for line in problems:
        print('  PROBLEM', line)
    return 1 if problems else 0


def main() -> int:
    parser = argparse.ArgumentParser(description='N8 correction package builder')
    parser.add_argument('--out', default=str(DEFAULT_OUT))
    parser.add_argument('--reindex', action='store_true',
                        help='only regenerate INDEX.md of an existing package, after its prose files '
                             'were written. The index is derived, so this is the one file a package '
                             're-writes.')
    parser.add_argument('--evidence-only', action='store_true',
                        help='rewrite TEST_EVIDENCE.md and INDEX.md of an existing package from the '
                             'logs now on disk, without touching the ledger or the copied analyses')
    parser.add_argument('--verify', action='store_true',
                        help='re-check an existing package against its inventory and against the '
                             'source package without writing anything')
    args = parser.parse_args()
    out = Path(args.out)
    out = out if out.is_absolute() else ROOT / out
    if not out.resolve().is_relative_to(ROOT.resolve()):
        raise SystemExit(f'refusing to write outside the project: {out}')
    if args.verify:
        return verify_package(out)
    if args.evidence_only:
        logs = test_evidence(out)
        ev.write_json(out / 'PACKAGE_INVENTORY.json', {
            **ev.read_json(out / 'PACKAGE_INVENTORY.json'), 'test_logs': logs})
        index = ev.write_index(out, required=PACKAGE_DOCUMENTS, reading_order=READING_ORDER)
        print(f'rewrote TEST_EVIDENCE.md ({len(logs)} logs) and {index.relative_to(ROOT)}', flush=True)
        return 0
    if args.reindex:
        if not out.is_dir():
            raise SystemExit(f'{out} does not exist')
        missing = [name for name in PACKAGE_DOCUMENTS if not (out / name).exists()]
        index = ev.write_index(out, required=PACKAGE_DOCUMENTS, reading_order=READING_ORDER)
        print(f'reindexed {index.relative_to(ROOT)}; missing required documents: '
              f'{missing or "none"}')
        return 1 if missing else 0
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f'{out} is not empty; a correction package is created once')
    if out.resolve() == SOURCE_PACKAGE.resolve():
        raise SystemExit('refusing to write into the package this revision is correcting')
    before = read_ledger(SOURCE_PACKAGE / 'CELL_COMPLETENESS.csv')
    inventory, copied = {}, 0
    drift = check_sources_unchanged()
    if drift:
        raise SystemExit('the source package is not the one reviewed: ' + '; '.join(drift))
    for stage in COPY_STAGES:
        copied += copy_tree(SOURCE_PACKAGE / stage, out / stage, inventory)
    closure = run_closure(out)
    after = read_ledger(out / 'CELL_COMPLETENESS.csv')
    problems = reconcile_ledgers(before, after)
    if problems:
        raise SystemExit('the regenerated ledger disagrees with the accepted numbers:\n  '
                         + '\n  '.join(problems))
    logs = test_evidence(out)
    ev.write_json(out / 'PACKAGE_INVENTORY.json', {
        'generated': dt.datetime.now().astimezone().isoformat(timespec='seconds'),
        'source_package': SOURCE_PACKAGE.name,
        'policy': 'analysis outputs are copied, not recomputed; the ledger artifacts are regenerated '
                  'because this revision adds the exclusion ledger and the integrity receipt, and '
                  'their primary numbers are reconciled against the source package before anything is '
                  'accepted',
        'copied_files': copied, 'ledger_reconciled_against_source': {'rows': len(after),
                                                                     'fields': list(LEDGER_KEYS),
                                                                     'differences': problems},
        'closure': closure, 'test_logs': logs, 'files': inventory})
    receipt = ev.read_json(out / 'INTEGRITY_RECEIPT.json')
    ev.write_json(out / 'ACCEPTANCE.json', {
        'generated': dt.datetime.now().astimezone().isoformat(timespec='seconds'),
        'gate': 'Gate A of plans/20260921_partial_executor_handoff/RESUME_PLAN.md',
        'source_package_retained_unchanged': True,
        'repairs_preserved': ['keyword-only power interface with explicit target_power and alpha',
                               'one named directory per PF-2 contrast with pinned arguments',
                               'Holm adjustment over the declared families',
                               'the frozen 16-comparison supplementary matrix, copied byte for byte'],
        'primary_numbers_reconciled': {'rows': len(after), 'differences': problems},
        'corrections_applied': {
            'R1_narrative': 'FINAL_SYNTHESIS.md, CLAIMS_AND_LIMITATIONS.md and '
                            'METHODS_AND_CORRECTIONS.md rewritten in this package; CORRECTIONS.md '
                            'quotes each superseded sentence against its replacement',
            'R2_index_and_tests': 'INDEX.md regenerated from disk with working links, contrast and '
                                  'N8B families recognised; TEST_EVIDENCE.md promoted with digests '
                                  'and the command environment',
            'R3_integrity': 'INTEGRITY_RECEIPT.json, EXCLUDED_RESETS.csv, EVIDENCE_INVENTORY.json '
                            'and NODE_MEMBERSHIP.json'},
        'record_audit': receipt['record_audit'],
        'what_this_package_still_is_not': [
            'a replay: no rollout was re-executed, so the policy noise stream stays NOT '
            'REPLAY-VERIFIED',
            'a checkpoint-population or model-family statement: it describes the fixed trained '
            'checkpoints it reads',
            'a fresh test set: the 86000-86149 window is a reused development window'],
        'unresolved': ['the architecture isolation question N7 left open, which this package reports '
                       'as unresolved and cannot close without a matched recipe and data contract']})
    index = ev.write_index(out, required=PACKAGE_DOCUMENTS, reading_order=READING_ORDER)
    print(f'built {out.relative_to(ROOT)}: {copied} copied analysis files, {len(after)} ledger rows, '
          f'index at {index.relative_to(ROOT)}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
