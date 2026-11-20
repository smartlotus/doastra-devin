"""Compile and render PAPER-02 with the existing bounded local paper toolchain."""
from pathlib import Path
import datetime
import hashlib
import json
import os
import re
import shutil
import subprocess
import unicodedata

import fitz

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parents[1]
ENGINE = ROOT / 'tmp/paper_toolchain/tectonic/tectonic.exe'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def original_integrity():
    manifest = json.loads((PAPER / 'SOURCE_MANIFEST.json').read_text(encoding='utf-8'))
    for rel, expected in manifest['original_files'].items():
        p = ROOT / rel
        assert p.stat().st_size == expected['bytes'] and sha(p) == expected['sha256'], rel
    return len(manifest['original_files'])


def main():
    assert ENGINE.is_file()
    assert shutil.disk_usage(PAPER).free >= 2 * 1024**3, 'At least 2 GiB free required.'
    originals = original_integrity()
    command = [str(ENGINE), '--only-cached', '--untrusted', '--keep-logs', '--keep-intermediates', 'main.tex']
    env = dict(os.environ, TECTONIC_CACHE_DIR=str(ROOT / 'tmp/paper_toolchain/cache'), OMP_NUM_THREADS='2')
    result = subprocess.run(command, cwd=PAPER, env=env, capture_output=True,
                            text=True, encoding='utf-8', errors='replace', timeout=180)
    (PAPER / 'build_console.log').write_text(result.stdout + '\n' + result.stderr, encoding='utf-8')
    if result.returncode:
        (PAPER / 'BUILD_FAILURE.json').write_text(json.dumps({
            'exit_code': result.returncode, 'command': command, 'global_installation_attempted': False,
            'log': 'build_console.log', 'old_sources_unchanged': original_integrity() == originals}, indent=2), encoding='utf-8')
        raise RuntimeError(result.stderr)
    log = (PAPER / 'main.log').read_text(encoding='utf-8', errors='replace')
    warnings = [line for line in log.splitlines() if re.search(
        r'Overfull \\[hv]box|undefined|Missing character|LaTeX Error', line, re.I)]
    underfull = sorted(set(line for line in log.splitlines() if 'Underfull' in line))
    pdf = PAPER / 'main.pdf'
    pdfhash = sha(pdf)
    render = PAPER / 'rendered' / pdfhash[:12]
    render.mkdir(parents=True, exist_ok=True)
    pages = []
    with fitz.open(pdf) as doc:
        fonts = {f[0]: f for page in doc for f in page.get_fonts(full=True)}
        embedded = all(doc.extract_font(xref)[3] and f[2] != 'Type3' for xref, f in fonts.items())
        for i, page in enumerate(doc):
            image = render / f'page_{i + 1}.png'
            page.get_pixmap(matrix=fitz.Matrix(1.4, 1.4), alpha=False).save(image)
            txt = page.get_text()
            (render / f'page_{i + 1}.txt').write_text(txt, encoding='utf-8')
            outside = [list(block[:4]) for block in page.get_text('blocks')
                       if block[0] < -0.5 or block[1] < -0.5
                       or block[2] > page.rect.width + 0.5 or block[3] > page.rect.height + 0.5]
            pages.append({'page': i + 1, 'image': image.relative_to(ROOT).as_posix(),
                          'image_sha256': sha(image), 'text_chars': len(txt), 'blocks_outside_page': outside})
        text = '\n'.join(page.get_text() for page in doc)
        page_count = len(doc)
    assert 6 <= page_count <= 24
    assert embedded and not warnings, (embedded, warnings)
    assert all(p['text_chars'] > 100 and not p['blocks_outside_page'] for p in pages)
    normalized_text = ' '.join(unicodedata.normalize('NFKC', text).split())
    for required in ['separately trained fixed-seed', '100 reset keys', 'hardware/software identity',
                     'Shared observations count once', 'reconstruction', '0.05', '34%', '33%', '110.866']:
        assert required in normalized_text, required
    assert original_integrity() == originals
    record = {
        'status': 'COMPILED_RENDERED_VISUAL_INSPECTION_PENDING',
        'observed_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'command': command, 'compile_exit_code': result.returncode,
        'pdf': pdf.relative_to(ROOT).as_posix(), 'pdf_sha256': pdfhash,
        'manuscript_sha256': sha(PAPER / 'manuscript.tex'), 'pages': page_count,
        'fonts_embedded': embedded, 'blocking_warnings': warnings,
        'underfull_spacing_warnings': underfull, 'render_scale': 1.4, 'page_records': pages,
        'engine_sha256': sha(ENGINE), 'pymupdf_version': fitz.VersionBind,
        'cached_TeX_resources_only': True, 'original_files_unchanged': originals,
        'output_bytes': sum(p.stat().st_size for p in PAPER.rglob('*') if p.is_file()),
        'new_experiments': 0, 'new_gpu': 0, 'new_physics': 0, 'new_VM': 0, 'web': 0,
        'submission': 'NOT_AUTHORIZED', 'visual_acceptance': 'PENDING_ACTUAL_PAGE_INSPECTION'
    }
    assert record['output_bytes'] <= 64 * 1024**2
    (PAPER / 'BUILD_RECEIPT.json').write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: record[k] for k in ['status', 'pages', 'fonts_embedded', 'blocking_warnings', 'pdf_sha256', 'output_bytes']}))


if __name__ == '__main__':
    main()
