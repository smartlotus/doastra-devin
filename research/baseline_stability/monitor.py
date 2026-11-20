"""Read-only N8 stage and aggregate progress; never issues controls."""
import argparse, json, time
from pathlib import Path
from . import config
from research.skill_recovery import common

LABELS={'audit':'历史初始化/拟合核查','train_6101':'固定随机状态训练 6101','train_6102':'固定随机状态训练 6102','evaluation':'三个已用池的 H6 稳定性评测'}

def snapshot(run=None):
    from .control import status
    run=Path(run or config.RUN); state=status(run); hb=run/'heartbeat.json'
    beat=common.read_json(hb) if hb.exists() else {}
    age=round(time.time()-hb.stat().st_mtime,1) if hb.exists() else None
    budgets=[]
    for path in run.rglob('budget_ledger.json') if run.exists() else []:
        item=common.read_json(path); budgets.append(f"{path.parent.relative_to(run)}: {item['spent_seconds']:.1f}/{item['cap_seconds']:.0f}s")
    lines=['N8 基线校准与跨初态池稳定性 | 只读监控','',str(run),
        f"状态: {state.get('observed_status',state['status'])} | owner={state['owner_alive']} dispatcher={state['dispatch_alive']}",
        f"阶段: {LABELS.get(state.get('current_stage'),state.get('current_stage','等待手动发车'))}",
        f"阶段完成: {len([i for i in state.get('stages',{}).values() if i['status']=='COMPLETE'])}/4",
        f"心跳: {beat.get('updated_utc','--')} | 年龄: {age if age is not None else '未知'}s",
        f"暂停: {'请求中' if (run/'STOP').exists() and state['owner_alive'] else state['status'] if state['status']=='PAUSED' else '未请求'}",
        f"评测总进度: {state['episodes_committed']}/120"]
    if 'updates' in beat: lines.append(f"当前训练: {beat['updates']}/{beat['updates_planned']} | 监督损失: {beat.get('supervised_loss','--')}")
    if 'audit_models_done' in beat: lines.append(f"核查: {beat['audit_models_done']}/{beat['audit_models_planned']}")
    if 'pool' in beat: lines.append(f"模型: {beat.get('model')} | 池: {beat['pool']} | seed: {beat.get('reset_seed','--')} | 回合步: {beat.get('episode_step','--')}")
    if 'resource_wait' in beat: lines.append('资源: '+beat['resource_wait'])
    if state.get('last_error'): lines.append('错误: '+state['last_error'])
    try:
        result=__import__('subprocess').run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=3)
        lines.append('GPU 利用率%, 已用MiB, 总MiB: '+(result.stdout.strip() if result.returncode==0 else '未知'))
    except (OSError,TimeoutError,__import__('subprocess').TimeoutExpired): lines.append('GPU: 遥测未知')
    lines+=['累计预算: '+('; '.join(budgets) or '尚未消费'),
        '人工操作: 发车/暂停/恢复使用同名 BAT；Q 只关闭监控。',
        '无新方法/独立确认主张；科学未达门与技术失败分开。']
    dispatch=run/'DISPATCH.json'
    if dispatch.exists(): lines.append('日志: '+common.read_json(dispatch)['log'])
    return '\n'.join(lines)

def main(argv=None):
    parser=argparse.ArgumentParser(); parser.add_argument('--run',default=str(config.RUN)); parser.add_argument('--once',action='store_true'); args=parser.parse_args(argv)
    if Path(args.run).resolve()!=config.RUN.resolve(): raise ValueError('N8 monitor binds exact run')
    while True:
        if not args.once: print('\033[2J\033[H',end='')
        print(snapshot(args.run),flush=True)
        if args.once: return 0
        for _ in range(20):
            if __import__('os').name=='nt':
                import msvcrt
                if msvcrt.kbhit():
                    key=msvcrt.getwch()
                    if key in ('\x00','\xe0'): msvcrt.getwch()
                    elif key.lower()=='q': return 0
            time.sleep(.1)

if __name__=='__main__': raise SystemExit(main())
