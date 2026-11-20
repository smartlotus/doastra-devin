# P3 run wrapper: executes run_p3.py args passed via env on colab
import os, subprocess, sys
os.chdir("/content/pub")
os.environ["LEROBOT_SRC"] = "/content/lerobot-old"
args = os.environ.get("P3_ARGS", "--episodes 20 --conditions 2 --batch_size 100")
cmd = f"{sys.executable} run_p3.py {args} --git_sha {os.environ.get('GIT_SHA','unknown')}"
print("+", cmd, flush=True)
subprocess.run(cmd, shell=True, check=False)
print("RUN_DONE")
