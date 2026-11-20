"""Official read-only whoami with existing project credentials; no VM controls."""
from scripts.colab_cli_20261020 import cli as base


def identity_scope(arguments):
    if arguments != ['whoami']:
        raise SystemExit('Only the official read-only identity command is allowed.')


if __name__ == '__main__':
    base.check_scope=identity_scope
    base.main()
