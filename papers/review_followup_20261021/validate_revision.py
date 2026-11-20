"""Verify PAPER-02 against its actual sources, mapped edits, build and page review."""
from pathlib import Path
import csv
import datetime
import hashlib
import json

import fitz

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(name):
    return json.loads((PAPER / name).read_text(encoding='utf-8'))


def main():
    m = load('SOURCE_MANIFEST.json')
    b = load('BUILD_RECEIPT.json')
    v = load('VISUAL_ACCEPTANCE.json')
    checks = []

    def check(name, condition):
        checks.append({'check': name, 'pass': bool(condition)})
        assert condition, name

    check('all_preserved_S1_L1_files_unchanged', all(
        (ROOT / p).stat().st_size == meta['bytes'] and sha(ROOT / p) == meta['sha256']
        for p, meta in m['original_files'].items()))
    check('PAPER_01_inputs_unchanged', all(sha(ROOT / p) == h for p, h in m['review_inputs'].items()))
    check('copied_class_tables_figures_byte_identical', all(sha(PAPER / p) == h for p, h in m['copied_asset_sha256'].items()))
    source = (ROOT / 'papers/20261017_fte_paper_v2_act/manuscript.tex').read_bytes().decode('utf-8')
    revised = (PAPER / 'manuscript.tex').read_bytes().decode('utf-8')
    with (PAPER / 'REVISION_CHANGE_MAP.csv').open(encoding='utf-8-sig', newline='') as f:
        edits = list(csv.DictReader(f))
    check('five_documented_changes', len(edits) == m['exact_reversible_changes'] == 5)
    expected = source
    for edit in edits:
        check(edit['change_id'] + '_single_original_anchor', expected.count(edit['original_text']) == 1)
        expected = expected.replace(edit['original_text'], edit['revised_text'], 1)
    check('all_revision_changes_exactly_explained', expected == revised)
    reverted = revised
    for edit in reversed(edits):
        reverted = reverted.replace(edit['revised_text'], edit['original_text'], 1)
    check('inverse_changes_recover_original_bytes', reverted.encode('utf-8') == source.encode('utf-8'))
    check('bibliography_unchanged', source.split(r'\begin{thebibliography}')[1] == revised.split(r'\begin{thebibliography}')[1])
    old_stats = source.split(r'\subsection{Statistical estimands}')[1].split('We report models separately.')[1].split(r'\subsection{Common deployment-cost protocol}')[0]
    new_stats = revised.split(r'\subsection{Statistical estimands}')[1].split('We report models separately.')[1].split(r'\subsection{Common deployment-cost protocol}')[0]
    check('original_Holm_families_and_intervals_text_unchanged', old_stats == new_stats)
    check('original_reconstruction_provenance_copied_exactly',
          (PAPER / 'SOURCE_PROVENANCE_ORIGINAL.md').read_bytes() ==
          (ROOT / 'papers/20261017_fte_paper_v2_act/SOURCE_README.md').read_bytes())
    check('main_entrypoint_same_TeX_content', (PAPER / 'main.tex').read_text(encoding='utf-8') ==
          (ROOT / 'papers/20261017_fte_paper_v2_act/main.tex').read_text(encoding='utf-8'))
    check('English_manuscript_and_readme', not any('\u4e00' <= c <= '\u9fff' for c in revised + (PAPER / 'README.md').read_text(encoding='utf-8')))
    pdf = PAPER / 'main.pdf'
    check('exact_current_PDF_bound_to_build_and_visual_review', sha(pdf) == b['pdf_sha256'] == v['pdf_sha256'])
    check('exact_current_source_bound_to_manifest_build_review',
          sha(PAPER / 'manuscript.tex') == m['revised_manuscript_sha256'] == b['manuscript_sha256'] == v['manuscript_sha256'])
    check('compilation_succeeded_and_fonts_embedded', b['compile_exit_code'] == 0 and b['fonts_embedded'])
    check('no_overflow_missing_characters_or_undefined_references', not b['blocking_warnings'])
    check('every_current_render_actually_inspected', v['pages_seen'] == list(range(1, b['pages'] + 1)) and v['status'] == 'PASS_ACTUAL_ALL_PAGE_VISUAL_REVIEW')
    check('all_inspected_images_unchanged', all(sha(ROOT / p['image']) == p['image_sha256'] for p in b['page_records']))
    check('visual_review_bound_to_same_page_images', v['image_sha256_by_page'] == {str(p['page']): p['image_sha256'] for p in b['page_records']})
    with fitz.open(pdf) as doc:
        check('11_page_PDF_and_all_page_text_present', len(doc) == b['pages'] == 11 and all(len(p.get_text()) > 100 for p in doc))
    size = sum(p.stat().st_size for p in PAPER.rglob('*') if p.is_file())
    check('small_local_output_under_64_MiB', size < 64 * 1024**2)
    report = {
        'status': 'PASS_INTERNAL_REVIEWABLE_PAPER_02',
        'observed_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'checks': checks, 'check_count': len(checks), 'pages': b['pages'], 'mapped_changes': len(edits),
        'original_files_unchanged': len(m['original_files']), 'copied_assets_unchanged': len(m['copied_asset_sha256']),
        'pdf_sha256': sha(pdf), 'manuscript_sha256': sha(PAPER / 'manuscript.tex'),
        'build_receipt_sha256': sha(PAPER / 'BUILD_RECEIPT.json'),
        'visual_acceptance_sha256': sha(PAPER / 'VISUAL_ACCEPTANCE.json'),
        'output_bytes_before_final_receipt': size,
        'preserved_underfull_spacing_warnings': b['underfull_spacing_warnings'],
        'scope': 'Compiled, locally inspected internal clarification; no new science, independent peer review, online bibliography check, venue compliance or submission.',
        'new_VM': 0, 'new_gpu': 0, 'new_physics': 0, 'new_training': 0, 'web': 0,
        'backup': 'Separate exact private remote receipt required; this file is not proof of upload.'
    }
    (PAPER / 'FINAL_ACCEPTANCE.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: report[k] for k in ['status', 'check_count', 'pages', 'mapped_changes', 'original_files_unchanged', 'pdf_sha256']}))


if __name__ == '__main__':
    main()
