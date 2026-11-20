"""Compile/render the strong-model comparison paper with the existing local toolchain."""
import argparse
from pathlib import Path
import hashlib
import json
import os
import re
import subprocess
import tempfile
import uuid
import fitz

ROOT = Path(__file__).resolve().parents[2]
PAPER = Path(__file__).resolve().parent
ENGINE = ROOT / 'tmp/paper_toolchain/tectonic/tectonic.exe'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def publish_bytes(path, content):
    """Replace build artifacts atomically, preserving an existing reader's copy."""
    if path.is_file() and path.read_bytes() == content:
        return
    pending = path.with_name(path.name + '.' + uuid.uuid4().hex + '.pending')
    with pending.open('xb') as stream:
        stream.write(content)
    pending.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pdf', default='main.pdf', help='PDF filename in the manuscript directory')
    args = parser.parse_args()
    if Path(args.pdf).name != args.pdf or not args.pdf.endswith('.pdf'):
        parser.error('--pdf must be a PDF filename in the manuscript directory')
    assert ENGINE.is_file()
    with tempfile.TemporaryDirectory(prefix='pushing-paper-', dir=ROOT / '.runtime') as scratch:
        out = Path(scratch)
        result = subprocess.run([str(ENGINE), '--keep-logs', '--keep-intermediates',
                                 '--outdir', str(out), 'main.tex'], cwd=PAPER,
                                env=dict(os.environ, TECTONIC_CACHE_DIR=str(ROOT / 'tmp/paper_toolchain/cache')),
                                capture_output=True, text=True, encoding='utf8', errors='replace', timeout=300)
        publish_bytes(PAPER / 'build_console.log', (result.stdout + '\n' + result.stderr).encode('utf8'))
        if result.returncode:
            raise RuntimeError(result.stderr)
        for name in ('main.aux', 'main.log', 'main.out'):
            publish_bytes(PAPER / name, (out / name).read_bytes())
        pdf = PAPER / args.pdf
        (out / 'main.pdf').replace(pdf)
    log = (PAPER / 'main.log').read_text(encoding='utf8', errors='replace')
    warnings = [s for s in log.splitlines()
                if re.search(r'Overfull \\[hv]box|undefined|Missing character|LaTeX Error', s, re.I)]
    pdfhash = sha(pdf)
    render = PAPER / 'rendered' / pdfhash[:12]
    render.mkdir(parents=True, exist_ok=True)
    page_records = []
    with fitz.open(pdf) as doc:
        fonts = {f[0]: f for page in doc for f in page.get_fonts(full=True)}
        embedded = all(doc.extract_font(k)[3] and f[2] != 'Type3' for k, f in fonts.items())
        for i, page in enumerate(doc):
            image = render / f'page_{i+1}.png'
            page.get_pixmap(matrix=fitz.Matrix(1.3, 1.3)).save(image)
            page_records.append(dict(page=i + 1, path=str(image.relative_to(ROOT)), sha256=sha(image),
                                     text_chars=len(page.get_text())))
        text = '\n'.join(p.get_text() for p in doc)
        pages = len(doc)
    assert 5 <= pages <= 24
    assert embedded and not warnings, (embedded, warnings)
    evidence = json.loads((PAPER / 'derived.json').read_text(encoding='utf8'))
    act = evidence['act']
    for needle in (f'{act["k"]}/{act["n"]}', '1/12', '0/12', '74/100', '34/100', '8.648', '7,188', '41/100'):
        assert needle in text, needle
    record = dict(status='COMPILED_EXPORTED_VISUAL_ACCEPTANCE_PENDING', pdf=str(pdf.relative_to(ROOT)),
                  sha256=pdfhash, pages=pages, fonts_embedded=embedded, warnings=warnings,
                  page_records=page_records, manuscript_words_approx=len(text.split()),
                  derived_sha256=sha(PAPER / 'derived.json'),
                  act_evidence=dict(last_accepted=act.get('last_accepted'),
                                    accepted=act['n'], success=act['k'],
                                    trace_coverage=evidence['act_trace']['n'],
                                    reporting='DESCRIPTIVE_COUNTS_NO_ACT_INTERVALS_OR_TESTS'),
                  source_sha256={str(p.relative_to(ROOT)): sha(p) for p in PAPER.rglob('*')
                                 if p.is_file() and p.suffix in ('.tex', '.py', '.png') and 'rendered' not in p.parts},
                  engine_sha256=sha(ENGINE), new_gpu=0, new_physics=0, submission='NOT_AUTHORIZED')
    publish_bytes(PAPER / 'BUILD_RECEIPT.json', (json.dumps(record, indent=2) + '\n').encode('utf8'))
    print(json.dumps({k: record[k] for k in ['status', 'pages', 'fonts_embedded', 'warnings',
                                             'manuscript_words_approx', 'sha256']}))


if __name__ == '__main__':
    main()
