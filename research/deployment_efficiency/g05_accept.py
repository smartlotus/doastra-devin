"""Automatic G05 acceptance entry point.

The plan names this file; the gate logic itself lives in
:mod:`research.deployment_efficiency.g05_report` so that there is exactly one
implementation of the acceptance rules and one source of thresholds - the frozen
protocol. This module is the command-line surface only.

Usage::

    & $PY -B research/deployment_efficiency/g05_accept.py <report.json> `
        --protocol reports/deployment_direction_20261003/G05_PROTOCOL.json

Exit codes (the contract a caller scripts against):

``0``  ``G05_DEV_GATE_PASS``      - a registered candidate meets quality, size
                                    and latency gates
``4``  ``G05_DEV_GATE_MISS``       - the round ran and no candidate qualified
``5``  ``G05_ADMISSION_BLOCKED``  - an integrity condition blocks acceptance
``2``  usage or input error
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from research.deployment_efficiency import g05_report  # noqa: E402


def main(argv=None):
    return g05_report.main(argv)


if __name__ == '__main__':
    raise SystemExit(main())