"""Read-only status view over the official CLI's file transport. Q/Esc close only."""
import argparse
import base64
import datetime
import json
import signal
import sys
import time
from entry import configure, SESSION, ENDPOINT

RUN="/content/drive/MyDrive/doastra_round2/b1_qualification/b1_r2_q_b36d28036974"


def get_json(client,path):
    value=client._request("GET",path,params={"content":"1"})
    raw=value.get("content","")
    if value.get("format")=="base64":raw=base64.b64decode(raw).decode("utf8")
    return json.loads(raw) if isinstance(raw,str) else raw


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--once",action="store_true")
    p.add_argument("--training",action="store_true")
    args=p.parse_args()
    state=configure()
    s=state.get_session(SESSION)
    if s.endpoint!=ENDPOINT:raise RuntimeError("Wrong runtime assignment")
    from colab_cli.contents import ContentsClient
    client=ContentsClient(s)
    terminal=None
    def bound(signum,frame):raise TimeoutError("Read-only file request timed out")
    previous=signal.signal(signal.SIGALRM,bound)
    if sys.stdin.isatty():
        import termios,tty
        terminal=termios.tcgetattr(sys.stdin)
        tty.setcbreak(sys.stdin.fileno())
    try:
        print(SESSION+" | owner01a158e1 | "+("B1 base30 ACT training" if args.training else "B1 base30 recovery"),flush=True)
        print("Q/Esc or Ctrl+C closes this read-only view. No control keys.",flush=True)
        while True:
            try:
                signal.alarm(30)
                status=get_json(client,"/content/doastra_round2/"+("B1_TRAIN_STATUS.json" if args.training else "B1_CLI_STATUS.json"))
                signal.alarm(0)
                stamp=status.get("utc")
                age=round(time.time()-stamp,1) if isinstance(stamp,(float,int)) else None
                view=dict(observed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                          event=status.get("event"),step=status.get("step"),
                          elapsed_s=status.get("elapsed_s",status.get("elapsed")),event_age_s=age,
                          error=status.get("error"),run=status.get("run",RUN),target=status.get("target"))
                print(json.dumps(view),flush=True)
            except FileNotFoundError:
                signal.alarm(0)
                print("Fixed qualification has not created STATUS.json yet.",flush=True)
            except Exception as exc:
                signal.alarm(0)
                print("Observation failed: "+type(exc).__name__+"; worker state is unchanged.",flush=True)
            if args.once:return
            if terminal is not None:
                import select
                ready,_,_=select.select([sys.stdin],[],[],2)
                if ready and sys.stdin.read(1).lower() in ("q","\x1b"):return
            else:time.sleep(2)
    except KeyboardInterrupt:
        print("Observer closed; no worker signal sent.",flush=True)
    finally:
        signal.alarm(0);signal.signal(signal.SIGALRM,previous)
        if terminal is not None:termios.tcsetattr(sys.stdin,termios.TCSADRAIN,terminal)


if __name__=="__main__":main()
