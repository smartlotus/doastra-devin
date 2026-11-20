"""Explicit H01 BAT controls; observation cannot launch or resume workers."""
import argparse
import json
import shutil

from .storage import ROOT, PROJECT, inside, read_json
from .runtime import Blocked
from .horizon_runtime import PLAN_PATH, load_plan, verify_preparation, verify_request, launch, resume, plan_path_for


def selected(operation, kind='cubeplace_horizon'):
    if operation:
        return inside(operation)
    files = {'cubeplace_placement': 'placement_selected.json', 'cubeplace_ablation': 'ablation_selected.json',
             'cubeplace_provenance': 'provenance_selected.json', 'cubeplace_residual': 'residual_selected.json'}
    path = ROOT / '.runtime/control' / files.get(kind, 'horizon_selected.json')
    if not path.exists():
        raise Blocked('尚无该诊断 operation；先发车，或传入明确operation路径')
    return inside(read_json(path)['operation'])


def main(kind='cubeplace_horizon'):
    # Plan-driven side-line stages read their own frozen plan; without an entry here a new kind would silently
    # fall through to the H01 horizon plan and display the wrong contract before a launch.
    placement = kind in ('cubeplace_placement', 'cubeplace_ablation', 'cubeplace_provenance', 'cubeplace_residual')
    path = plan_path_for(kind)
    parser = argparse.ArgumentParser(description='CubePlace 冻结对照诊断，未明确执行时仅预览')
    parser.add_argument('action', choices=('preview', 'launch', 'pause', 'resume', 'monitor', 'status'))
    parser.add_argument('--operation')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--json', action='store_true')
    args = parser.parse_args()
    if args.action in ('preview', 'launch'):
        plan = load_plan(path) if placement else load_plan()
        if not args.execute or args.action == 'preview':
            try:
                verify_preparation(path) if placement else verify_preparation()
                status, note = 'READY_FOR_EXPLICIT_LAUNCH', '准备完成，等待用户发车；旧版本/CP4保持关闭'
            except (OSError, KeyError, ValueError, RuntimeError) as exc:
                status, note = 'PREPARATION_INCOMPLETE', str(exc)
            details = {'status': status, 'note': note, 'protocol': plan['protocol'],
                              'models': len(plan['models']), 'execute_steps': [4] if placement else [4, 1], 'new_training_updates': 0,
                              'episode_cap': plan['episode_cap'], 'active_cap_minutes': plan['active_cap_seconds']/60,
                              'disk_free_required_GiB': 5, 'plan': str(path), 'executed': False,
                              'feedback_conditions': plan.get('chart_modes') if placement else None,
                              'reused_reference_units': len(plan.get('reference_units', []))}
            if args.json:
                print(json.dumps(details, ensure_ascii=False, indent=2))
            else:
                from .cubeplace_monitor import render, gpu_snapshot
                units = [{'id': u['id'], 'label': u['label'], 'kind': u['kind'], 'total': u['episode_cap'],
                          'execution_steps': u.get('execution_steps'), 'feedback_mode': u.get('feedback', {}).get('mode'), 'progress': None} for u in plan['units']]
                print(render({'kind': kind, 'title': plan['title'] + '（未发车）',
                    'state': {'status': status}, 'progress': {'error': note if status == 'PREPARATION_INCOMPLETE' else None},
                    'units': units, 'pause_requested': False, 'stage_budget': {'session_seconds': 0, 'cap_seconds': plan['active_cap_seconds']},
                    'operation': '未创建；发车时分配唯一operation', 'log': '发车后显示独立worker日志',
                    'disk_free_bytes': shutil.disk_usage(ROOT).free, 'gpu': gpu_snapshot()}, shutil.get_terminal_size((112, 38)).columns))
                reused = ('（另复用已关闭operation的 %d 个记录单元）' % len(plan['reference_units'])) if plan.get('reference_units') else ''
                print("%d个固定模型 / %d个配对初态 / 新增最多%d回合%s / 不训练；启动时重新检查资源。"
                      % (len(plan['models']), len(plan['initial_states']), plan['episode_cap'], reused))
                if (PROJECT / '.runtime/campaign.lock').exists():
                    print('资源准入：主线独占锁仍存在；发车将拒绝，等待该任务按自身协议释放。代码准备状态与资源空闲分开。')
            return 0
        print(json.dumps(launch(plan_path=path) if placement else launch(), ensure_ascii=False, indent=2))
        return 0
    operation = selected(args.operation, kind)
    if read_json(operation / 'request.json').get('kind') != kind:
        raise Blocked('操作入口与所选任务不一致；请指定对应operation')
    if args.action in ('monitor', 'status'):
        from .cubeplace_monitor import monitor
        monitor(operation, once=args.action == 'status', json_output=args.json)
        return 0
    verify_request(operation)
    if not args.execute:
        print(json.dumps({'action': args.action, 'operation': str(operation), 'executed': False}, ensure_ascii=False))
        return 0
    if args.action == 'pause':
        from .operator import pause
        result = pause(operation)
    else:
        result = resume(operation)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
