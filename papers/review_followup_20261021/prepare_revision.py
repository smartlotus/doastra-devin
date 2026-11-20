"""Prepare PAPER-02 by exact, reversible textual edits to the preserved S1 source."""
from pathlib import Path
import csv
import datetime
import difflib
import hashlib
import json
import re

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parents[1]
S1 = ROOT / 'papers/20261017_fte_paper_v2_act'
L1 = ROOT / 'papers/20261019_capability_envelope_resource_study_v1'
REVIEW = ROOT / 'reports/project_realignment_20261021/evidence_digest/paper_review'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    assert not (PAPER / 'manuscript.tex').exists(), 'Existing revision is not overwritten.'
    originals = {
        p.relative_to(ROOT).as_posix(): {'bytes': p.stat().st_size, 'sha256': sha(p)}
        for folder in (S1, L1) for p in sorted(folder.rglob('*')) if p.is_file()
    }
    source = (S1 / 'manuscript.tex').read_bytes().decode('utf-8')
    newline = '\r\n' if '\r\n' in source else '\n'
    edits = [
        ('P02-01', 'Author placeholder',
         r'\author{Anonymous Submission}', r'\author{Anonymous Internal Draft}',
         'Identify the deliverable as an unsubmitted internal draft without assigning authors or a venue.', 'PAPER-02 assignment'),
        ('P02-02', 'Abstract',
         'trains two independent 5,000-update endpoints',
         'trains two separately trained fixed-seed 5,000-update endpoints',
         'Separate trained endpoints from independent scientific confirmation or population seed inference.', 'PAPER-01 S1-01; REVISION_DECISIONS section 2'),
        ('P02-03', 'Statistical estimands',
         'for 1,500 outcomes across 15 policy instances.',
         'for 1,500 outcomes across 15 policy instances. These are repeated model evaluations on the same 100 reset keys, not 1,500 independent initial states or training repetitions.',
         'State the unit of repeated observation explicitly; all original counts and tests remain unchanged.', 'PAPER-01 S1-02; VALIDATION success_counts'),
        ('P02-04', 'Common deployment-cost protocol',
         'ACT has a separate fresh-process protocol on this host with its native current-frame input; its timings are not silently pooled with the historical protocol.',
         'Native ACT was profiled in a separate fresh-process window with its native current-frame input. Exact hardware/software identity is not established by the archived ACT profile records; these timings are not pooled with the historical protocol.',
         'Remove the unsupported same-host implication without asserting a demonstrated hardware mismatch.', 'PAPER-01 REVISION_DECISIONS section 5; archived_ACT_profile_hardware_fields'),
    ]
    overlap = (
        'A companion internal diagnostic report, \\emph{Capability Envelopes and Deployment Costs of Lightweight Visuomotor Policies: An Evidence-Bounded Study of SO100 Planar Pushing}, '
        'reuses the retained home-state outcomes, ACT contrasts and serving-cost records presented here. Its spatial scan and teacher-screen analyses address a separate diagnostic question. '
        'Shared observations count once; the companion is not an independent replication of this study or evidence for a new generalization method.'
    )
    provenance = (
        'This internal revision inherits the editable V2 source. That source builds on a transparent V1 reconstruction from the trusted 15 October source: '
        'the exact editable source of the selected optimized 17 October PDF was unavailable. The reconstruction is not relabeled as recovered exact source. '
        'This revision adds no experiments or model outcomes.'
    )
    anchor = r'\section*{Reproducibility and Disclosure}'
    edits.append(('P02-05', 'Reproducibility and Disclosure', anchor,
                  anchor + newline + overlap + newline + newline + provenance + newline,
                  'Disclose shared evidence, the bounded companion contribution and inherited reconstruction provenance.',
                  'PAPER-01 MANUSCRIPT_OVERLAP; original SOURCE_README; byte-identical six numerical artifacts'))
    revised = source
    for _, _, old, new, _, _ in edits:
        assert revised.count(old) == 1, old
        revised = revised.replace(old, new, 1)
    inverse = revised
    for _, _, old, new, _, _ in reversed(edits):
        assert inverse.count(new) == 1
        inverse = inverse.replace(new, old, 1)
    assert inverse == source, 'All changes must be fully explained by the exact edit map.'
    assets = {'ieeeconf.cls'}
    assets.update(re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}', source))
    assets.update(re.findall(r'\\tablerows\{([^}]+)\}', source))
    for rel in sorted(assets):
        src = S1 / rel
        assert src.is_file() and not (PAPER / rel).exists(), rel
        (PAPER / rel).write_bytes(src.read_bytes())
    (PAPER / 'manuscript.tex').write_bytes(revised.encode('utf-8'))
    (PAPER / 'SOURCE_PROVENANCE_ORIGINAL.md').write_bytes((S1 / 'SOURCE_README.md').read_bytes())
    (PAPER / 'REVISION.diff').write_text(''.join(difflib.unified_diff(
        source.splitlines(keepends=True), revised.splitlines(keepends=True),
        fromfile='preserved_S1/manuscript.tex', tofile='PAPER-02/manuscript.tex')),
        encoding='utf-8', newline='')
    with (PAPER / 'REVISION_CHANGE_MAP.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['change_id', 'location', 'original_text', 'revised_text', 'reason', 'evidence'])
        writer.writerows(edits)
    record = {
        'task': 'PAPER-02', 'observed_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'original_files': originals,
        'review_inputs': {p.relative_to(ROOT).as_posix(): sha(p) for p in
                          [REVIEW / 'CLAIM_EVIDENCE_MAP.csv', REVIEW / 'MANUSCRIPT_OVERLAP.md',
                           REVIEW / 'REVISION_DECISIONS.md', REVIEW / 'VALIDATION.json']},
        'copied_asset_sha256': {rel: sha(PAPER / rel) for rel in sorted(assets)},
        'base_manuscript_sha256': sha(S1 / 'manuscript.tex'),
        'revised_manuscript_sha256': sha(PAPER / 'manuscript.tex'),
        'exact_reversible_changes': len(edits), 'outside_mapped_changes': 0,
        'bibliography_unchanged': source.split(r'\begin{thebibliography}')[1] == revised.split(r'\begin{thebibliography}')[1],
        'old_sources_modified': False, 'new_experiments': 0,
        'new_results_from_R2_MIX_Smol_pi0': False,
        'scope': 'Internal S1 clarification; L1 preserved as a linked diagnostic report, no independent replication claim.'
    }
    (PAPER / 'SOURCE_MANIFEST.json').write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'prepared': True, 'edits': len(edits), 'copied_assets': len(assets),
                      'original_files_fingerprinted': len(originals), 'manuscript_sha256': record['revised_manuscript_sha256']}))


if __name__ == '__main__':
    main()
