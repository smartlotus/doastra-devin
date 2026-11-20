"""Explicit local-source Git adapter for pip; never writes package provenance.

Caller supplies a reviewed JSON map using PI0_OFFLINE_GIT_CONFIG and places a
launcher named git first on its child-only PATH. Git network protocols remain
blocked. Only clone and pinned fetch of exact mapped URLs are translated; results come from
real Git. No globally installed executable or config is changed.
"""
import json
import os
from pathlib import Path
import subprocess
import sys


def translate(argv, sources):
    if argv and argv[0] == 'fetch':
        if (len(argv) != 4 or argv[1] != '-q' or argv[2] not in sources
                or argv[3] != sources[argv[2]]['commit']):
            raise ValueError('Fetch must match an approved URL and frozen commit')
        return ['fetch', '--update-shallow', '-q', sources[argv[2]]['repository'], argv[3]]
    if not argv or argv[0] != 'clone':
        return argv
    # Recognize only the pip invocation tested here, reject new option shapes.
    args = argv[1:]
    flags = [arg for arg in args if arg.startswith('--')]
    if any(arg not in ('--filter=blob:none', '--quiet') for arg in flags):
        raise ValueError('Unsupported pip clone flags')
    positional = [arg for arg in args if not arg.startswith('--')]
    if len(positional) != 2 or positional[0] not in sources:
        raise ValueError('Clone URL is not an approved offline source')
    url, destination = positional
    return ['clone', '--local', '--no-hardlinks', '--quiet',
            sources[url]['repository'], destination]


def main():
    config = json.loads(Path(os.environ['PI0_OFFLINE_GIT_CONFIG']).read_text())
    real_git = str(Path(config['git']).resolve(strict=True))
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_CONFIG')}
    env.update(GIT_CONFIG_NOSYSTEM='1', GIT_CONFIG_GLOBAL=os.devnull,
               GIT_ALLOW_PROTOCOL='file', GIT_LFS_SKIP_SMUDGE='1',
               GIT_CONFIG_COUNT='1', GIT_CONFIG_KEY_0='core.longpaths',
               GIT_CONFIG_VALUE_0='true')
    args = sys.argv[1:]
    translated = translate(args, config['sources'])
    if args and args[0] == 'clone':
        source = config['sources'][[arg for arg in args[1:] if not arg.startswith('--')][0]]
        actual = subprocess.check_output([real_git, '-C', source['repository'], 'rev-parse', 'HEAD'],
                                         env=env, text=True, timeout=15).strip()
        if actual != source['commit']:
            raise ValueError('Cached repository differs from frozen commit')
        subprocess.run([real_git, '-C', source['repository'], 'fsck', '--full'],
                       env=env, check=True, timeout=30, stdout=subprocess.DEVNULL)
    # No shell, output rewriting, origin rewriting or direct_url.json mutation.
    return subprocess.call([real_git, *translated], env=env)


if __name__ == '__main__':
    sys.exit(main())
