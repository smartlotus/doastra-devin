"""Original retained Windows guard enters this formal Plan; no implicit launch."""
import argparse


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--binding',required=True);parser.add_argument('--ticket',required=True)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--closeout',action='store_true');mode.add_argument('--readback-only',action='store_true');args=parser.parse_args()
    if args.readback_only:
        from .readback_only import run
        return run(args.binding,args.ticket)
    from .host_plan import Plan
    from host_runner import run
    return run(Plan(),args.binding,args.ticket,only_closeout=args.closeout)


if __name__=='__main__':raise SystemExit(main())
