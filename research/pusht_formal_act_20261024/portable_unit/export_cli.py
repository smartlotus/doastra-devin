"""Run final export with the exact pinned training interpreter after child exit."""
import argparse
from pathlib import Path
from .manifest import verify
from .formal_identity import contract
from .access_boundary import from_manifest
from .provider_persistence import Publisher
from .export_final import export_final


def main():
    p = argparse.ArgumentParser(); p.add_argument('--root', type=Path, required=True)
    p.add_argument('--run', type=Path, required=True); p.add_argument('--project-output', type=Path, required=True)
    a = p.parse_args(); m = verify(a.root); c = contract(a.root, m)
    boundary = from_manifest(a.root, m)
    result = export_final(a.run, a.project_output, c, Publisher.from_manifest(a.root, m, boundary))
    print(result)


if __name__ == '__main__': main()
