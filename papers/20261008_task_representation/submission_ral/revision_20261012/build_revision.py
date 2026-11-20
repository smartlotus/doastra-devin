"""Audit -> tables/figures -> official-template PDF -> mechanical checks.

Usage: python build_revision.py --tectonic PATH
No experiment is launched and no frozen experiment source is modified.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import re
import subprocess
from pypdf import PdfReader
import audit_evidence
import figures
import audit_correction
import integrate_sampler
import integrate_robot_prior

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]


def build(engine):
    evidence = audit_evidence.audit()
    audit_correction.audit()
    integrate_sampler.integrate()
    integrate_robot_prior.integrate()
    figures.build()
    env = dict(os.environ, TECTONIC_CACHE_DIR=str(ROOT/'tmp/paper_toolchain/cache'))
    command = [str(Path(engine).resolve()), '--keep-logs', '--keep-intermediates', 'manuscript.tex']
    result = subprocess.run(command, cwd=HERE, env=env, capture_output=True, text=True, encoding='utf-8', errors='replace')
    (HERE/'build_console.log').write_text(result.stdout+'\n'+result.stderr,encoding='utf-8')
    if result.returncode:
        raise RuntimeError('TeX failed; see build_console.log')
    pdf = HERE/'manuscript.pdf'
    reader = PdfReader(pdf)
    audit_evidence.require(1 <= len(reader.pages) <= 8, 'paper outside RA-L page ceiling')
    text = '\n'.join(p.extract_text() for p in reader.pages)
    audit_evidence.require(all(abs(float(p.mediabox.width)-612)<1 and abs(float(p.mediabox.height)-792)<1 for p in reader.pages), 'not US Letter')
    audit_evidence.require(all(s not in text for s in ['[Author', 'institution.edu', '??', '\\mathbf', '|---', '2026/10/12']), 'placeholder or render defect')
    audit_evidence.require(all(s in text for s in ['TABLE I', 'TABLE II', 'TABLE III', '3.4794', '1.1858', '268', '45', '2.10.0']), 'expected scientific content missing')
    logs = (HERE/'manuscript.log').read_text(encoding='utf-8', errors='replace')
    problems = [line for line in logs.splitlines() if re.search(r'Overfull \\[hv]box|undefined|Missing character|LaTeX Error',line,re.I)]
    audit_evidence.require(not problems, 'layout/reference warnings: '+repr(problems))
    manifest = {p.name:audit_evidence.sha(p) for p in HERE.iterdir() if p.suffix in ('.py','.tex','.cls','.pdf','.png','.csv')}
    receipt = {'status':'COMPILED_MECHANICAL_CHECKS_PASS', 'pages':len(reader.pages),
               'format':'official ieeeconf; double-column; US Letter; anonymous byline',
               'engine_sha256':audit_evidence.sha(engine), 'engine_command':command,
               'source_audit_sha256':audit_evidence.sha(HERE/'EVIDENCE_AUDIT.json'),
               'artifact_hashes':manifest,
               'visual_review_complete':False, 'scientific_submission_ready':False,
               'remaining':'claim/contribution review and reviewer reproduction package; human metadata deferred'}
    audit_evidence.write(HERE/'BUILD_RECEIPT.json',receipt)
    print(f'PDF compiled and checked: {len(reader.pages)} US Letter pages. Visual/scientific review remains.')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--tectonic',required=True)
    build(parser.parse_args().tectonic)
