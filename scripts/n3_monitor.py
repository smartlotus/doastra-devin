"""Read-only N3 TUI. Closing this window never stops the coordinator."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    try: return json.loads(path.read_text(encoding='utf-8-sig'))
    except (OSError, ValueError): return {}


def snapshot(run):
    h = read(run/'heartbeat.json'); m = read(run/'manifest.json')
    lines = ['DOASTRA | N3 LEARNING CALIBRATION | READ-ONLY',
             'Run: '+str(run), 'Status: '+h.get('status', 'READY - waiting for manual launch')]
    age = time.time()-(run/'heartbeat.json').stat().st_mtime if (run/'heartbeat.json').exists() else None
    lines.append('Heartbeat age: '+(f'{age:.0f}s (stale does not prove process exit)' if age is not None else '--'))
    lines.append('CPU audit workers: 2 | GPU workers: 1 (serial) | N4: disabled')
    used = h.get('active_seconds', h.get('used_seconds', 0))
    lines.append(f"Active budget: {used/3600:.2f} / {h.get('cap_seconds',28800)/3600:.1f} hours")
    lines.append('-'*90)
    for node in m.get('plan', []):
        p = run/node['id']; gate = read(p/'gate.json'); terminal = read(p/'terminal.json'); hb = read(p/'heartbeat.json')
        state = 'PASS' if gate.get('verdict') == 'PASS' or terminal.get('status') == 'COMPLETE' else h.get('status','PENDING') if h.get('stage') == node['id'] else 'PENDING'
        progress = ''
        if node['kind'] == 'train': progress = f"updates {hb.get('updates',0)}/{m['config']['updates']} loss={hb.get('loss','--')}"
        if node['kind'] == 'eval':
            count = len(list((p/'episodes').glob('*.json')))
            progress = f"episodes {count}/{m['config']['eval_count']}"
            if gate: progress += f" success/valid {gate.get('successes')}/{gate.get('valid')}"
        lines.append(f"{node['id']:<25} {state:<18} {progress}")
    lines += ['-'*90, 'Q: close monitor only. Pause: double-click 暂停N3.bat.',
              'Resume: double-click 发车N3.bat. Saved work is verified before reuse.',
              'ETA is not calibrated for N3 training; the 8-hour budget is not a completion estimate.']
    if h.get('log'):
        try:
            with Path(h['log']).open('rb') as f:
                f.seek(0,2); f.seek(max(0,f.tell()-3000)); tail=f.read().decode('utf-8',errors='replace').splitlines()[-4:]
            lines += ['Recent log:']+tail
        except OSError: pass
    return lines


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--run',type=Path,default=ROOT/'runs/n3_learning_calibration'); ap.add_argument('--snapshot',action='store_true')
    a=ap.parse_args()
    if a.snapshot:
        print('\n'.join(snapshot(a.run))); return
    if os.name=='nt':
        import ctypes
        k=ctypes.windll.kernel32; handle=k.GetStdHandle(-11); mode=ctypes.c_ulong()
        if k.GetConsoleMode(handle,ctypes.byref(mode)): k.SetConsoleMode(handle,mode.value|4)
    try:
        while True:
            width,height=shutil.get_terminal_size((110,36))
            print('\x1b[H\x1b[2J'+'\n'.join(line[:width-1] for line in snapshot(a.run)[:height-1]),flush=True)
            if os.name=='nt':
                import msvcrt
                if msvcrt.kbhit() and msvcrt.getwch().lower()=='q': break
            time.sleep(1)
    except KeyboardInterrupt: pass


if __name__=='__main__': main()
