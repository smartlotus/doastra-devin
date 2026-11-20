"""Chinese read-only dashboard. No control key handlers and no state writes."""
import argparse
import json
import os
import re
from pathlib import Path
import shutil
import time
import unicodedata
from research.skill_recovery import common
from . import config
REPORT=common.ROOT/'reports/feedback_cycle_20261010'

LABELS={'PREPARED_NOT_LAUNCHED':'已准备 · 等待发车','READY':'正在派发','RUNNING':'正在运行',
        'FAILED_DISPATCH':'派发退出 · 实验未启动',
        'COMPLETE':'执行结束','PAUSED':'已暂停','PAUSE_REQUESTED':'暂停请求中 · 等待保存',
        'BUDGET_EXHAUSTED':'预算耗尽 · 原run保留','TECHNICAL_VALIDATION_FAILED':'输入核验失败 · 不计策略失败',
        'FAILED':'执行异常 · 查日志','WAITING_RESOURCE':'等待GPU/渲染资源'}


def read(path):
    try: return json.loads(Path(path).read_text(encoding='utf-8-sig'))
    except (OSError,ValueError): return {}


def width(text): return sum(2 if unicodedata.east_asian_width(c) in ('W','F') else 1 for c in text)
def fit(text,size):
    out=''
    for char in str(text):
        if width(out+char)>size: return out[:-1]+'…'
        out+=char
    return out+' '*(size-width(out))


def panel(title,lines,size):
    inner=size-4
    return ['+'+'-'*(size-2)+'+', '| '+fit(title,inner)+' |', '+'+'-'*(size-2)+'+']+[
        '| '+fit(line,inner)+' |' for line in lines]+['+'+'-'*(size-2)+'+']


def count_units(run):
    count=0; summaries={}
    for path in Path(run).glob('model_*/units/diagnostic/*.json'):
        doc=read(path); row=doc.get('row',{})
        if not row: continue
        count+=1; key=f"{row.get('train_seed')} {row.get('arm')}"
        total,success=summaries.get(key,(0,0)); summaries[key]=(total+1,success+int(row.get('success',False)))
    return count,summaries


def resource_text():
    from scripts.rbc_monitor import gpu_line
    raw=gpu_line()
    match=re.search(r'GPU util/mem:\s*(\d+),\s*(\d+),\s*(\d+)',raw)
    if match:
        util,used,total=match.groups()
        return f'GPU占用 {util}% | 显存 {used}/{total} MiB（实时采样）'
    return 'GPU遥测：'+raw


def snapshot(run=config.RUN,columns=100,compact=False):
    run=Path(run); state=read(run/'PIPELINE_STATE.json'); cfg=read(config.PLAN/'CONTRACT.json')
    total=cfg.get('diagnostic',{}).get('episodes',240); count,summaries=count_units(run)
    alive=common.owner_alive(run)
    raw=state.get('status','PREPARED_NOT_LAUNCHED')
    if raw=='READY' and not alive:
        from research.g2_diagnostic.control import dispatch_alive,launcher_alive
        if not dispatch_alive(run) and not launcher_alive(state):raw='FAILED_DISPATCH'
    if (run/'STOP').exists() and alive: raw='PAUSE_REQUESTED'
    target=Path(state.get('current_run',run)); hb=read(target/'heartbeat.json')
    status=LABELS.get(raw,raw); filled=int(24*count/total) if total else 0
    bar='['+'#'*filled+'-'*(24-filled)+']'
    stage=hb.get('stage',state.get('current_stage','等待手动发车'))
    now=time.strftime('%Y-%m-%d %H:%M:%S')
    if hb.get('stage')=='WAITING_GPU' and raw=='RUNNING': status='等待GPU/渲染资源'
    if compact:
        lines=['F1 新初态/真实反馈 · 只读监控   '+now,'='*min(columns,80),
               f'状态：{status}  | 主worker：'+('存活' if alive else '未运行'),
               f'总进度：{bar} {count}/{total} ({100*count/total:.1f}%)','当前：'+str(stage),
               '-'*min(columns,80),'条件                 6101 已提交/成功       6102 已提交/成功']
        for arm,label in [('baseline_h6','H6原执行'),('noise_a','噪声A'),('anti_a','反号A'),('noise_b','噪声B'),('anti_b','反号B'),('baseline_h1','H1新反馈')]:
            a,aw=summaries.get(f'6101 {arm}',(0,0));b,bw=summaries.get(f'6102 {arm}',(0,0))
            lines.append(f'{label}                 {a:>2}/20  {aw:>2}             {b:>2}/20  {bw:>2}')
        for seed in (6101,6102):
            check=read(run/f'model_{seed}/INPUT_CHECK.json')
            rec=state.get('stages',{}).get(f'model_{seed}',{})
            lines.append(f"{seed}：{LABELS.get(rec.get('status'),rec.get('status','待启动'))} / 输入核验 {check.get('status','待执行')}")
        if hb:
            age=time.time()-(target/'heartbeat.json').stat().st_mtime;budget=read(target/'budget_ledger.json')
            lines += [f"核验 {hb.get('preflight_done','--')}/20 | 初态 {hb.get('seed','--')} | 回合步 {hb.get('episode_step','--')}/1000",
                      f"累计预算 {budget.get('spent_seconds',0)/60:.1f}/{budget.get('cap_seconds',3600)/60:.0f}分钟 | 心跳{age:.1f}秒前"]
            if age>30 and raw=='RUNNING':lines.append('心跳偏旧，核查进程/日志；不能自动视为已死亡')
        else: lines.append('预计20–35分钟计算，加载/输入核验另计；每模型累计预算≤60分钟')
        lines.append('资源：'+resource_text())
        lines += ['-'*min(columns,80),'上轮已核验：噪声均值收益+18.75/+13.75pp；本轮用新初态复验并比较H1反馈。']
        error=state.get('last_error') or hb.get('last_error') or read(run/'RESULT.json').get('detail',{}).get('error')
        if error:lines.append('异常：'+str(error))
        lines += ['控制用BAT；Q仅退出观察。此流程不自动进入G3/G4。',
                  '暂停等“已暂停”且worker退出再关机；已提交结果保留。',
                  'Run：'+str(run),'日志：'+str(state.get('stages',{}).get(state.get('current_stage'),{}).get('log','尚未派发'))]
        return '\n'.join(fit(line,max(60,columns)).rstrip() for line in lines)
    size=max(68,min(120,columns)); lines=[]
    lines+=panel('F1 新初态/真实反馈 · 只读监控   '+now,[
        f'状态：{status}   |   主worker：'+('存活' if alive else '未运行'),
        f'总进度：{bar}  {count}/{total} 回合 ({100*count/total:.1f}%)',
        f'当前：{stage}',
        '流程：6101输入核验 → 6101六条件 → 独立进程6102核验 → 6102六条件 → 报告后停止'],size)
    if hb:
        age=time.time()-(target/'heartbeat.json').stat().st_mtime
        budget=read(target/'budget_ledger.json')
        info=[f"当前初态：{hb.get('seed','--')}   回合步数：{hb.get('episode_step','--')}/1000",
              f"相机/首动作核验：{hb.get('preflight_done','--')}/{hb.get('preflight_planned',20)}",
              f"心跳：{hb.get('updated_utc','--')} UTC   ({age:.1f}秒前)",
              f"本模型累计预算：{budget.get('spent_seconds',0)/60:.1f} / {budget.get('cap_seconds',3600)/60:.0f} 分钟"]
        if raw=='RUNNING' and age>30: info.append('心跳偏旧：需核查进程与日志，不能据此判定已死亡')
        recent=list((target/'units/diagnostic').glob('*.json'))
        if raw=='RUNNING' and len(recent)>=10:
            dates=sorted(p.stat().st_mtime for p in recent)
            rate=(dates[-1]-dates[max(0,len(dates)-21)])/min(20,len(dates)-1)
            info.append(f'剩余约 {(total-count)*rate/60:.0f} 分钟（最近已提交回合速度；后续核验/等待未计）')
        elif raw=='PREPARED_NOT_LAUNCHED': info.append('估时：20–35分钟计算，输入核验/加载另计；每模型预算≤60分钟')
        lines+=panel('当前工作与资源',info,size)
    model_lines=[]
    for seed in (6101,6102):
        record=state.get('stages',{}).get(f'model_{seed}',{})
        input_check=read(run/f'model_{seed}/INPUT_CHECK.json')
        model_lines.append(f"种子{seed}：{LABELS.get(record.get('status'),record.get('status','尚未开始'))}  输入核验：{input_check.get('status','待执行')}")
        for arm,label in [('baseline_h6','H6原执行'),('noise_a','噪声A'),('anti_a','反号A'),('noise_b','噪声B'),('anti_b','反号B'),('baseline_h1','H1新反馈')]:
            done,wins=summaries.get(f'{seed} {arm}',(0,0)); model_lines.append(f'  {label:<5}  {done:>2}/20已提交  成功{wins:>2}（未提交回合不进入分母）')
    lines+=panel('逐模型/条件结果',model_lines,size)
    audit=read(REPORT/'ANALYSIS.json')
    if audit:
        lines+=panel('上一轮合格结果 · F1新初态尚待执行',[
            '两种子输入核验通过，240回合有效：噪声均值收益+18.75 / +13.75个百分点。',
            '两种子的初态簇区间均高于零；仍是已用开发状态，未证明广泛泛化或唯一敏感方向。',
            '本轮：新初态上的H6原执行、H1每步新观察、四个固定噪声/反号条件。'],size)
    error=state.get('last_error') or hb.get('last_error')
    receipt=read(run/'RESULT.json')
    if raw=='TECHNICAL_VALIDATION_FAILED': error=receipt.get('detail',{}).get('error','相机/首动作核验未通过；原证据保留')
    if error: lines+=panel('需要处理的异常',[str(error)],size)
    log=state.get('stages',{}).get(state.get('current_stage'),{}).get('log') or read(run/'DISPATCH.json').get('log','尚未派发')
    lines+=panel('操作与定位',[
        '发车/暂停/恢复：使用对应BAT。Q仅退出监控，F/P/R及方向键不控制实验。',
        '暂停后等“已暂停”且worker退出再关机；未提交回合可重算，已提交结果保留。',
        '完成、未达科研门、输入核验失败是不同情况。此流程不会自动训练G3/G4。',
        'Run：'+str(run),'日志：'+str(log)],size)
    return '\n'.join(lines)


def key_is_quit(reader):
    from research.p1_closeout.monitor import key_is_quit as original
    return original(reader)


def main(argv=None):
    parser=argparse.ArgumentParser();parser.add_argument('--once',action='store_true');parser.add_argument('--columns',type=int);parser.add_argument('--compact',action='store_true')
    args=parser.parse_args(argv)
    while True:
        size=shutil.get_terminal_size((100,30))
        print(('' if args.once else '\x1b[2J\x1b[H')+snapshot(columns=args.columns or size.columns,
                                                       compact=args.compact or size.lines<45),flush=True)
        if args.once: return 0
        for _ in range(20):
            if os.name=='nt':
                import msvcrt
                if msvcrt.kbhit() and key_is_quit(msvcrt.getch): return 0
            time.sleep(.1)


if __name__=='__main__':raise SystemExit(main())
