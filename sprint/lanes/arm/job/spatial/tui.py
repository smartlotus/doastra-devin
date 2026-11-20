"""Dependency-free Windows TUI with pure rendering and explicit controls."""
import os,re,shutil,sys,time,unicodedata
from .core import ROOT
from .control import Controller,SnapshotReader

ANSI=re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07]*(?:\x07|\x1b\\))")
def clean(text):
    return "".join(c for c in ANSI.sub("",str(text)) if c in "\t " or ord(c)>=32).replace("\t"," ")
def display_width(text):
    return sum(0 if unicodedata.combining(c) else 2 if unicodedata.east_asian_width(c) in ("W","F") else 1 for c in text)
def clip(text,width):
    text=clean(text)
    if display_width(text)<=width:return text
    out="";used=0
    for c in text:
        n=0 if unicodedata.combining(c) else 2 if unicodedata.east_asian_width(c) in ("W","F") else 1
        if used+n>max(0,width-1):break
        out+=c;used+=n
    return out+"…" if width else ""
def pad(text,width):return clip(text,width)+" "*max(0,width-display_width(clip(text,width)))
def duration(seconds):
    seconds=max(0,int(seconds or 0));h,seconds=divmod(seconds,3600);m,s=divmod(seconds,60)
    return f"{h:02d}:{m:02d}:{s:02d}"
LABELS={"READY":"待发车","STARTING":"发车预检中","RUNNING":"运行中","PAUSE_REQUESTED":"已请求暂停",
        "PAUSED":"已暂停","FAILED":"失败，请看日志","INTERRUPTED":"进程已退出/需检查",
        "COMPLETE":"已完成","COMPLETE_WITH_LIMITATIONS":"已结束，部分阶段未运行","COMPLETE_WITH_RESOURCE_LIMITATION":"完成，有资源限制","EXITED":"子进程已退出"}

def render_text(snapshot,width=110,height=36,message="",demo=False):
    w=max(1,width-1);h=max(1,height-1);s=snapshot
    if width<72 or height<22:
        return "\n".join(clip(x,w) for x in ["DOASTRA CONTROL","窗口建议至少 90列 × 32行",
                    "[F]发车 [P]暂停 [R]继续 [Q]退出",LABELS.get(s["state"],s["state"]),message][:h])
    total=sum(x["expected"] for x in s["stages"]);done=sum(x["done"] for x in s["stages"])
    mixed=s.get("units_mixed",False)
    if mixed:
        total=len(s["stages"]);done=sum(x["state"]=="PASS" for x in s["stages"])
    ratio=min(1,done/total) if total else 0
    bar="#"*int(ratio*28)+"-"*(28-int(ratio*28))
    selected=s["run"];name=os.path.basename(selected) if selected else "尚无正式运行"
    state=LABELS.get(s["state"],s["state"])
    age=s.get("heartbeat_age")
    pulse="未产生" if age is None else f"{age:.0f}s前"+("（较旧，勿直接判死）" if age>90 and s["active"] else "")
    hb=s.get("heartbeat",{})
    detail=f"样本: {hb.get('variant','—')}  {hb.get('condition','—')}  seed={hb.get('seed','—')}  步={hb.get('episode_steps','—')}/{hb.get('episode_limit','—')}"
    if str(s.get("stage","")).startswith("expert"):
        detail="样本: 专家执行中；当前seed、原语和误差见最新日志。"
    if mixed and "updates" in hb:
        detail=f"训练: {hb.get('updates')}/{hb.get('total_updates')} updates  loss={hb.get('loss','—')}  lr={hb.get('lr','—')}"
    unit_text="阶段完成" if mixed else "已落盘（未冻结阶段为计划估计）"
    lines=["DOASTRA / RESEARCH CONTROL"+("  [DEMO 演示，操作禁用]" if demo else "  LIVE"),
           f"状态: {state}   心跳: {pulse}   全局任务: {'活动' if s['any_active'] else '空闲'}",
           f"运行: {name}",
           f"进度: [{bar}] {done}/{total} {unit_text}",
           f"当前: {s.get('stage') or '—'}   已记录耗时: {duration(sum(x['seconds'] for x in s['stages']))}",
           detail,
           "-"*w,
           pad("阶段",20)+pad("已落盘/计划",18)+pad("成功/有效*",17)+pad("耗时",14)+"状态"]
    visible=s["stages"]
    if len(visible)>9:
        index=next((i for i,r in enumerate(visible) if r["id"]==s.get("stage")),len(visible)-1)
        start=max(0,min(index-3,len(visible)-9));visible=visible[start:start+9]
    for row in visible:
        count=f"{row['done']}/{'~' if row['estimated'] else ''}{row['expected']}"
        lines.append(pad(row["label"],20)+pad(count,18)+pad(row.get("metric",f"{row['success']}/{row['valid']}"),17)+
                     pad(duration(row["seconds"]),14)+row["state"])
    lines+=["* 策略：成功/有效；专家：合格/尝试。暂停在工作单元边界生效。"]
    runs=s["runs"]
    if height>=30:
        lines+=["-"*w,"运行记录 [↑/↓选择]"]
        idx=runs.index(selected) if selected in runs else 0
        start=max(0,min(idx-1,len(runs)-3))
        for run in runs[start:start+3]:
            lines.append((" > " if run==selected else "   ")+os.path.basename(run))
        if not runs:lines.append("   无正式任务。开发smoke不会被误继续。")
    lines+=["-"*w,"[F] 旧流程  [B] 学生再发车  [E] 专家采集  [P] 暂停  [R] 继续  [Q] 退出",
            clip(message or s.get("error") or "退出界面不停止任务；发车/继续前会阻止重复运行。",w),
            "最新日志"]
    room=max(1,h-len(lines))
    for line in (s["log"][-room:] or ["（暂无日志；已从命令行启动的任务请查看各run报告）"]):
        lines.append(line)
    return "\n".join(pad(line,w) for line in lines[:h])

def demo_snapshot():
    rows=[]
    from .control import STAGES
    expected=[16,4,240,1520,520,1400,248]
    for i,(key,label) in enumerate(STAGES):
        done=expected[i] if i<2 else 72 if i==2 else 0
        rows.append({"id":key,"label":label,"done":done,"expected":expected[i],"estimated":i>2,
                     "success":done if i<2 else 58 if i==2 else 0,
                     "valid":done,"seconds":[48,30,1890,0,0,0,0][i],
                     "state":"PASS" if i<2 else "RUN" if i==2 else "PENDING"})
    return {"run":"DEMO/campaign_example","runs":["DEMO/campaign_example"],"state":"RUNNING","active":True,
            "any_active":True,"stage":"baseline","stages":rows,"heartbeat_age":2,"stop_requested":False,
            "error":"","log":["演示画面，不对应真实科研结果。","baseline: 72/240 act_step1 home seed=31008",
                              "按Q退出演示。F/E/P/R在演示模式下均不会执行。"]}

def _enable_terminal():
    if os.name=="nt":
        import ctypes
        kernel=ctypes.windll.kernel32
        handle=kernel.GetStdHandle(-11);mode=ctypes.c_ulong()
        if kernel.GetConsoleMode(handle,ctypes.byref(mode)):
            kernel.SetConsoleMode(handle,mode.value|4)
def _key():
    import msvcrt
    if not msvcrt.kbhit():return None
    ch=msvcrt.getwch()
    if ch in ("\x00","\xe0"):
        ch=msvcrt.getwch()
        return "up" if ch=="H" else "down" if ch=="P" else None
    return ch.lower()

def run(snapshot_only=False,demo=False):
    reader=SnapshotReader();controller=Controller();selected=None;message=""
    if snapshot_only or not sys.stdin.isatty() or os.name!="nt":
        snap=demo_snapshot() if demo else reader.snapshot()
        print(render_text(snap,demo=demo));return 0
    _enable_terminal()
    sys.stdout.write("\x1b[?1049h\x1b[?25l");sys.stdout.flush()
    try:
        last=0;snap=demo_snapshot() if demo else reader.snapshot()
        while True:
            now=time.monotonic()
            if now-last>=1:
                try:
                    snap=demo_snapshot() if demo else reader.snapshot(selected)
                except Exception as exc:
                    message="状态暂时读取失败："+str(exc)
                if snap["run"]:selected=snap["run"]
                size=shutil.get_terminal_size((110,36))
                text=render_text(snap,size.columns,size.lines,message,demo)
                colored=[]
                for i,line in enumerate(text.splitlines()):
                    style="\x1b[1;36m" if i==0 else "\x1b[1;32m" if line.startswith("[F]") else "\x1b[0m"
                    if "操作未执行" in line:style="\x1b[33m"
                    colored.append(style+line)
                sys.stdout.write("\x1b[H"+"\n".join(colored)+"\x1b[0m\x1b[J");sys.stdout.flush()
                last=now
            key=_key()
            if key in ("q","\x03"):break
            if key in ("up","down") and snap["runs"]:
                runs=snap["runs"];idx=runs.index(selected) if selected in runs else 0
                selected=runs[(idx+(-1 if key=="up" else 1))%len(runs)];last=0
            if key in ("f","b","e","p","r"):
                try:
                    if demo:raise RuntimeError("DEMO模式：控制操作已禁用")
                    if key in ("f","b","e"):
                        op=controller.launch(expert_only=key=="e",student=key=="b")
                        selected=reader.read(op/"request.json")["run"];message="发车请求已提交，正在预检。"
                    elif key=="p":
                        controller.pause();message="已请求暂停；等待当前单集/原语结束，不强杀进程。"
                    else:
                        if not selected:raise RuntimeError("请先选择一个未完成的正式运行")
                        controller.resume(selected);message="继续请求已提交；子进程将复核完整身份。"
                except Exception as exc:message="操作未执行："+str(exc)
                last=0
            time.sleep(.05)
    except KeyboardInterrupt:pass
    finally:
        sys.stdout.write("\x1b[0m\x1b[?25h\x1b[?1049l");sys.stdout.flush()
    return 0

















