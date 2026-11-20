"""Prepare a pinned source checkout without pip's partial-clone filter.

Does not install packages or manufacture pip direct_url provenance.
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess


def checkout(repository, destination, commit):
    repository = Path(repository).resolve()
    destination = Path(destination).absolute()
    if not re.fullmatch(r'[0-9a-f]{40}', commit):
        raise ValueError('Full lowercase commit SHA required')
    if destination.exists():
        raise FileExistsError('Use a fresh destination; failed checkouts are retained')
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_CONFIG')}
    env.update(GIT_CONFIG_NOSYSTEM='1', GIT_CONFIG_GLOBAL=os.devnull,
               GIT_ALLOW_PROTOCOL='file', GIT_LFS_SKIP_SMUDGE='1')

    def git(*args):
        return subprocess.run(['git', *map(str, args)], env=env, check=True,
                              capture_output=True, text=True, timeout=60).stdout.strip()

    # Verify actual objects first; a shallow bundle passing verify was insufficient.
    actual = git('-C', repository, 'rev-parse', 'HEAD')
    if actual != commit:
        raise ValueError('Repository HEAD differs from frozen commit')
    git('-C', repository, 'fsck', '--full')
    # Native local clone preserves the shallow boundary without partial-clone RPC.
    # No hardlinks: deployment output must not share mutable objects with input.
    git('clone', '--local', '--no-hardlinks', '--no-checkout', repository, destination)
    git('-C', destination, 'checkout', '--detach', commit)
    if git('-C', destination, 'rev-parse', 'HEAD') != commit:
        raise ValueError('Checkout identity differs')
    git('-C', destination, 'fsck', '--full')
    return dict(status='SOURCE_CHECKOUT_VERIFIED_NOT_INSTALLED', commit=commit,
                destination=str(destination), lfs_assets='Pointers retained; source only')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repository', required=True)
    parser.add_argument('--destination', required=True)
    parser.add_argument('--commit', required=True)
    args = parser.parse_args()
    print(json.dumps(checkout(args.repository, args.destination, args.commit), indent=2))
