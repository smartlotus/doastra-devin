"""Kaggle subprocess entrypoint for one exact B1 segment unit."""
import argparse
from pathlib import Path
from research.pusht_formal_act_20261024.portable_unit.manifest import read
from .segment_worker import execute


def main(argv=None):
    parser=argparse.ArgumentParser()
    parser.add_argument('--dataset',required=True);parser.add_argument('--output',required=True)
    parser.add_argument('--unit',required=True);parser.add_argument('--runtime-revision',required=True)
    parser.add_argument('--seconds',type=int,required=True);parser.add_argument('--reserve',type=int,required=True)
    parser.add_argument('--predecessor')
    args=parser.parse_args(argv)
    unit=read(args.unit)
    predecessor=read(args.predecessor) if args.predecessor else None
    result=execute(Path(args.dataset),Path(args.output),unit,
                   runtime_revision_sha256=args.runtime_revision,seconds=args.seconds,
                   save_reserve_seconds=args.reserve,predecessor=predecessor)
    print(result['status'])
    return 0


if __name__=='__main__':raise SystemExit(main())
