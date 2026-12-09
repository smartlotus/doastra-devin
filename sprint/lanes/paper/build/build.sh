#!/bin/sh
# One-click rebuild of every manuscript artifact from merged data, then the PDF.
# Usage (repo root or anywhere):  sh sprint/lanes/paper/build/build.sh
set -e
ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"
cd "$ROOT"
python3 -B sprint/lanes/paper/build/build_all.py
python3 -B sprint/lanes/paper/build/make_robotica.py
cd sprint/lanes/paper/manuscript
latexmk -pdf -interaction=nonstopmode main.tex
echo "== built manuscript/main.pdf =="
