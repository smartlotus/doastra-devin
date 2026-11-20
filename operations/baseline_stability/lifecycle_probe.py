"""CPU-only Windows detach fixture, no formal run, environment, model or experiment."""
import json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'src'))
from research.skill_recovery import common

def main():
    folder=ROOT/'.runtime'/f'n8_lifecycle_{time.time_ns()}'
    folder.mkdir(parents=True)
    helper=folder/'helper.py'
    helper.write_text("import json,os,sys,time\nfrom pathlib import Path\np=Path(sys.argv[1])\nfor i in range(6):\n time.sleep(.5)\n (p/'child.json').write_text(json.dumps({'pid':os.getpid(),'tick':i+1}))\n(p/'COMPLETE').write_text('CPU fixture done')\n",encoding='utf-8')
    parent=folder/'parent.py'
    parent.write_text("import sys\nfrom pathlib import Path\nsys.path.insert(0,sys.argv[1]);sys.path.insert(0,str(Path(sys.argv[1])/'src'))\nfrom research.baseline_stability.control import spawn_detached\np=Path(sys.argv[2]);child=spawn_detached([sys.executable,'-B',str(p/'helper.py'),str(p)],sys.argv[1],p/'child.log')\nprint(child.pid,flush=True)\n",encoding='utf-8')
    completed=subprocess.run([sys.executable,'-B',str(parent),str(ROOT),str(folder)],capture_output=True,text=True,timeout=30)
    if completed.returncode:raise RuntimeError(completed.stderr)
    pid=int(completed.stdout.strip());import psutil
    child=psutil.Process(pid);created=child.create_time();live_after_parent=child.is_running()
    deadline=time.monotonic()+15
    while not (folder/'COMPLETE').exists() and time.monotonic()<deadline:time.sleep(.2)
    report={'status':'PASS' if live_after_parent and (folder/'COMPLETE').exists() else 'FAIL',
        'parent_exited':True,'child_alive_after_parent_exit':live_after_parent,'child_pid':pid,'child_created':created,
        'final_tick':common.read_json(folder/'child.json')['tick'] if (folder/'child.json').exists() else 0,
        'no_formal_run_created':not (ROOT/'runs/baseline_stability_20261011').exists(),
        'fixture_directory':str(folder),'scope':'CPU helper, same detach flags; no GPU or experiment executed'}
    common.write_json(ROOT/'reports/baseline_stability_20261011/LIFECYCLE_VERIFICATION.json',report)
    print(json.dumps(report));return 0 if report['status']=='PASS' else 1

if __name__=='__main__':raise SystemExit(main())
