"""Read-only branch01 status; it has no dispatch, pause or recovery control."""
import argparse
import json
import os
from pathlib import Path
import time

LAB = Path(__file__).resolve().parent
PROJECT = LAB.parents[1]
REPORT = PROJECT / 'reports/branch1_cubeplace_20261019'
OPERATION = LAB / '.runtime/control/operations/20261011_122421_residual_79f88a7a'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig')) if path.is_file() else {}


def owner(token, *, require_lab=True):
    import psutil
    if 'pid' not in token or 'created' not in token:
        return 'UNKNOWN'
    try:
        proc = psutil.Process(token['pid'])
        if abs(proc.create_time() - token['created']) > .01:
            return 'EXITED_PID_REUSED'
        cmd = ' '.join(proc.cmdline())
        if require_lab and 'manipulation_lab' not in cmd and 'p2_recovery_adapter.py' not in cmd:
            return 'UNKNOWN_COMMAND_MISMATCH'
        return 'LIVE'
    except psutil.NoSuchProcess:
        return 'EXITED'
    except psutil.AccessDenied:
        return 'UNKNOWN_ACCESS_DENIED'


def snapshot():
    identity = read(REPORT / 'current_identity.json')
    evaluation = LAB / 'runs/evaluation/cubeplace_residual_20261011_B_886102_residual'
    budget = read(OPERATION / 'cubeplace_budget.json')
    head = read(LAB / '.runtime/training/cubeplace_residual_20261011_B_886102/TRAINING_REPORT.json')
    task = 'b1_memory_result_decision_20261020_v1'
    packet = PROJECT / 'webhelp/chatgpt_review' / task
    current = LAB / '.runtime/branch1_handoff_20261020_v2'
    science_result = read(current / 'RESULT.json')
    phase_run = LAB / '.runtime/branch1_phase_20261020_v2'
    corrective_run = LAB / '.runtime/branch1_corrective_qualification_20261020_v1'
    corrective_result = read(corrective_run / 'RESULT.json')
    closure = read(REPORT / 'VERSION_DECISION.json')
    resource_owner = read(PROJECT / '.runtime/campaign.lock')
    workflow = {'D0_raw_stage_result_present': (REPORT / 'B1_D0_RESULT.json').is_file(),
                'data_audit_present': (REPORT / 'DATA_AUDIT.json').is_file(),
                'web_task': task,
                'web_attempt_registered': (packet / 'DELIVERY_ATTEMPT.json').is_file(),
                'web_answer_captured': (packet / 'capture.json').is_file(),
                'version_closure': closure,
                'memory_parity': {key: read(REPORT / 'MEMORY_PARITY_RESULT.json').get(key)
                                  for key in ('status', 'branch', 'anchors', 'training_admitted')},
                'corrective': {'state': read(corrective_run / 'STATE.json').get('status', 'NOT_PREPARED'),
                               'owner': owner(read(corrective_run / 'owner.json')),
                               'qualified': corrective_result.get('qualified'),
                               'verdict': corrective_result.get('verdict', 'UNKNOWN'),
                               'rows': corrective_result.get('rows', []),
                               'budget': read(corrective_run / 'BUDGET.json')},
                'current_scientific_run': str(current),
                'current_scientific_state': read(current / 'STATE.json').get('status', 'UNKNOWN'),
                'current_owner': owner(read(current / 'owner.json')),
                'current_committed': len(list((current / 'episodes').glob('*/episode.json'))),
                'current_budget': read(current / 'BUDGET.json'),
                'registered_verdict': science_result.get('verdict', 'UNKNOWN'),
                'model_summaries': science_result.get('summaries', {}),
                'phase_pilot': {'state': read(phase_run / 'STATE.json').get('status', 'NOT_PREPARED'),
                                'committed': len(list((phase_run / 'episodes').glob('*/episode.json'))), 'planned': 4,
                                'owner': owner(read(phase_run / 'owner.json')),
                                'summaries': read(phase_run / 'RESULT.json').get('summaries', {}),
                                'verdict': read(phase_run / 'RESULT.json').get('verdict', 'UNKNOWN'),
                                'resource_lease_present': bool(resource_owner),
                                'resource_owner_state': owner(resource_owner, require_lab=False) if resource_owner else 'FREE',
                                'resource_task': Path(resource_owner.get('run', '')).name if resource_owner else None},
                'workflow_document': str(PROJECT / 'docs/BRANCH01_TWO_ENDPOINT_WORKFLOW.md')}
    return {'observed_at_epoch': time.time(), 'operation': str(OPERATION),
            'stored_state': read(OPERATION / 'state.json').get('status', 'UNKNOWN'),
            'owner_now': owner(read(OPERATION / 'process.json')),
            'head_updates_reported': head.get('updates_run'),
            'candidate_committed_receipts': len(list((evaluation / 'episodes').glob('*/episode.json'))),
            'candidate_planned': 10, 'results_present': (OPERATION / 'results/RESULTS.json').exists(),
            'saved_active_seconds': budget.get('session_seconds'), 'saved_cap_seconds': budget.get('cap_seconds'),
            'identity_audit_observed_at': identity.get('observed_at', 'UNKNOWN'),
            'last_preparation_audit': identity.get('checks', {}).get('preparation', {}),
            'workflow': workflow,
            'next_action': closure.get('next_action', 'Closed corrective producer; inspect the single pending web decision; no extra collection/training'),
            'eta': 'No current-version work queued' if closure else 'No active experiment; web decision generation time UNKNOWN',
            'readonly': True}


def quit_key(first, read_next=None):
    if first in ('\x00', '\xe0'):
        if read_next:
            read_next()
        return False
    return first.lower() == 'q' or first == '\x1b'


def render(value):
    print('支线01 | 方块抓取、搬运、放置 | 只读监控')
    print('Q / Esc 关闭观察窗口；不改变实验。F/R/P/方向键无控制功能。\n')
    workflow = value['workflow']
    print('当前B1科研线：本地执行 + 网页科学规划，持续接续')
    if workflow['version_closure']:
        print('本版本: STOP_CURRENT_VERSION | 当前计划按科学停止出口收口')
        print('稳定自主技能: 未建立 | 新方法/独立确认: 未成立 | 无后续发车阶段')
    corrective = workflow['corrective']
    print('纠偏资格:', corrective['state'], '| 实际进程:', corrective['owner'],
          '| 完整分母:', len(corrective['rows']), '/2 | 合格:', corrective['qualified'])
    for row in corrective['rows']:
        print('root', row['root'], '| 触发:', row['triggered'], '| 专家动作:', row['teacher_queries'],
              '| 完整成功:', row['full_task_success'], '| 终止:', row['termination'])
    print('纠偏结论:', corrective['verdict'], '| 不补root、不追加采集或训练')
    parity = workflow['memory_parity']
    print('CPU记忆接口对齐:', parity['status'], '| 固定位置:', parity['anchors'],
          '| 分支:', parity['branch'], '| 训练准入:', parity['training_admitted'])
    print('下一步:', value['next_action'])
    pilot = workflow['phase_pilot']
    print('历史H4小试:', pilot['state'], '| 回合:', pilot['committed'], '/4')
    if pilot['summaries']:
        for seed, summary in pilot['summaries'].items():
            print('小试模型', seed, ': 抬起', summary['lift40'], '/2，辅助完整成功', summary['assisted_full'], '/2')
        print('小试结论:', pilot['verdict'], '；不追加窗口搜索')
    if pilot['state'] == 'PREPARED' and pilot['resource_lease_present']:
        print('资源排队:', pilot['resource_task'], '| 所有者:', pilot['resource_owner_state'], '；未抢占或启动重复worker')
    print('D0原始阶段诊断:', workflow['D0_raw_stage_result_present'], '| 数据审计:', workflow['data_audit_present'])
    print('当前交接诊断:', workflow['current_scientific_state'], '| 实际进程:', workflow['current_owner'],
          '| 已提交回合:', workflow['current_committed'], '/ 20')
    budget = workflow['current_budget']
    print('活动预算:', round(budget.get('active_seconds', 0), 2), '/', budget.get('cap_seconds', '?'), '秒')
    for seed, summary in workflow['model_summaries'].items():
        print('模型', seed, ': 接触', summary['contact40'], '/10，抬起', summary['lift40'],
              '/10，专家前缀辅助完整成功', summary['assisted_full'], '/10')
    print('注册判决:', workflow['registered_verdict'], '（不计为自主学生成功）')
    print('下一科学工作包:', workflow['web_task'], '| 投递尝试已登记:', workflow['web_attempt_registered'],
          '| 完整回答归档:', workflow['web_answer_captured'])
    print('\n下方是旧P2独立历史运行，不代表整个B1科研线停止。')
    print('原运行标签:', value['stored_state'], '| 当前进程:', value['owner_now'])
    print('头训练报告:', value['head_updates_reported'], '/ 1000 更新')
    print('候选闭环收据:', value['candidate_committed_receipts'], '/ 10 | 最终结果:', value['results_present'])
    print('保存的累计活动预算:', value['saved_active_seconds'], '/', value['saved_cap_seconds'], '秒')
    print('最近身份审计时间:', value['identity_audit_observed_at'])
    print('最近准备门审计:', value['last_preparation_audit'].get('status', 'UNKNOWN'))
    print(value['last_preparation_audit'].get('error', '未读取审计错误'))
    print('旧P2估时: 未运行；前置条件未通过。当前科研线见上方实际状态。')
    print('\n当前没有实验排队；本版本已科学收口。' if workflow['version_closure']
          else '\n当前没有实验运行；等待同一网页的新科学决定，时间未知。')
    print('报告:', REPORT / 'CURRENT_STATUS.md')
    print('运行:', value['operation'])
    print('注意: 进程/收据数量为实时读取；准备门与权重核验为上方时间的历史审计。')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--monitor', action='store_true')
    parser.add_argument('--json', action='store_true')
    args = parser.parse_args()
    while True:
        value = snapshot()
        if args.json:
            print(json.dumps(value, ensure_ascii=False, indent=2))
            return
        if args.monitor:
            print('\033[2J\033[H', end='')
        render(value)
        if not args.monitor:
            return
        for _ in range(20):
            if os.name == 'nt':
                import msvcrt
                if msvcrt.kbhit() and quit_key(msvcrt.getwch(), msvcrt.getwch):
                    return
            time.sleep(.1)


if __name__ == '__main__':
    main()
