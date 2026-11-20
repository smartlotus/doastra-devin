"""Build a prospective prefix copy; never edit an old packet or launch work."""
import argparse
import hashlib
from pathlib import Path

ORIGINAL_SHA = '3bba7d0ae02148c67de70af939bf7567301e36f7f4f3f679a4846ba91c58dffa'
OLD = b"'PREFIX-'+item.relative_to(directory).as_posix().replace('/','-')"
NEW = b"'PREFIX-'+digest(item.relative_to(directory).as_posix())"


def revised_bytes(source):
    raw = Path(source).read_bytes()
    if hashlib.sha256(raw).hexdigest() != ORIGINAL_SHA or raw.count(OLD) != 1:
        raise ValueError('Exact original prefix source required')
    return raw.replace(OLD, NEW)


def build(source, output):
    raw = revised_bytes(source)
    with Path(output).open('xb') as stream:
        stream.write(raw)
    return hashlib.sha256(raw).hexdigest()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source'); parser.add_argument('output')
    args = parser.parse_args()
    print(build(args.source, args.output))
