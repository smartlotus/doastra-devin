import argparse
import json


def main():
    import sys
    if len(sys.argv) > 1 and sys.argv[1] in ('cubeplace-control', 'cubeplace-observe', 'horizon-control', 'placement-control', 'placement-ablation-control', 'placement-provenance-control', 'placement-residual-control'):
        command = sys.argv.pop(1)
        if command == 'placement-control':
            from .horizon_control import main as placement_main
            return placement_main(kind='cubeplace_placement')
        if command == 'placement-ablation-control':
            from .horizon_control import main as ablation_main
            return ablation_main(kind='cubeplace_ablation')
        if command == 'placement-provenance-control':
            from .horizon_control import main as provenance_main
            return provenance_main(kind='cubeplace_provenance')
        if command == 'placement-residual-control':
            from .horizon_control import main as residual_main
            return residual_main(kind='cubeplace_residual')
        if command == 'horizon-control':
            from .horizon_control import main as cubeplace_main
        elif command == 'cubeplace-control':
            from .cubeplace_control import main as cubeplace_main
        else:
            from .cubeplace_monitor import main as cubeplace_main
        return cubeplace_main()
    parser = argparse.ArgumentParser(description="Isolated manipulation data, ACT training and evaluation")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status")
    sub.add_parser("verify-assets")
    check = sub.add_parser("preflight")
    check.add_argument("--render", action="store_true")
    for name in ("monitor", "launch-menu", "estimate", "operator-status"):
        ui = sub.add_parser(name)
        ui.add_argument("--plan", default="configs/operator_plan.json")
        ui.add_argument("--once", action="store_true")
    sampling_ui = sub.add_parser("sampling-monitor")
    sampling_ui.add_argument("--spec", required=True)
    sampling_ui.add_argument("--once", action="store_true")
    c3_ui = sub.add_parser("c3-pilot")
    c3_ui.add_argument("--once", action="store_true")
    sub.add_parser("c3-report")
    r1_ui = sub.add_parser("r1-pilot")
    r1_ui.add_argument("--once", action="store_true")
    sub.add_parser("r1-report")
    r2_ui = sub.add_parser("r2-pilot")
    r2_ui.add_argument("--once", action="store_true")
    sub.add_parser("r2-report")
    r3_ui = sub.add_parser("r3-pilot")
    r3_ui.add_argument("--once", action="store_true")
    sub.add_parser("r3-report")
    c4_ui = sub.add_parser("c4-dose")
    c4_ui.add_argument("--launch", action="store_true")
    c4_ui.add_argument("--once", action="store_true")
    sampling_compare = sub.add_parser("compare-sampling")
    sampling_compare.add_argument("--uniform-run", required=True)
    sampling_compare.add_argument("--balanced-run", required=True)
    sampling_compare.add_argument("--spec", required=True)
    sampling_compare.add_argument("--out", required=True)
    dispatch = sub.add_parser("operator-launch")
    dispatch.add_argument("--plan", default="configs/operator_plan.json")
    dispatch.add_argument("--stage", choices=("collect", "prepare", "train", "baseline", "evaluate", "compare", "spatial", "core", "full"), required=True)
    dispatch.add_argument("--execute", action="store_true")
    for name in ("operator-worker", "operator-pause", "operator-resume"):
        operation = sub.add_parser(name)
        operation.add_argument("--operation", required=True)
    contrast = sub.add_parser("compare")
    contrast.add_argument("--before", required=True)
    contrast.add_argument("--after", required=True)
    contrast.add_argument("--out", required=True)
    collect = sub.add_parser("collect")
    collect.add_argument("--config", required=True)
    collect.add_argument("--execute", action="store_true")
    prepare = sub.add_parser("prepare-data")
    prepare.add_argument("--runs", nargs="+", required=True)
    prepare.add_argument("--out", required=True)
    prepare.add_argument("--split-seed", type=int, default=82001)
    prepare.add_argument("--resume", action="store_true")
    prepare.add_argument("--resource-scope", choices=("shared_project", "manipulation_lab"), default="shared_project")
    audit = sub.add_parser("audit-data")
    audit.add_argument("--dataset", required=True)
    for name in ("train", "train-resume"):
        trainer = sub.add_parser(name)
        trainer.add_argument("--run", required=True)
        trainer.add_argument("--config")
        trainer.add_argument("--dataset")
        trainer.add_argument("--execute", action="store_true")
        trainer.add_argument("--pause-after", type=int)
    for name in ("evaluate", "evaluate-resume", "evaluation-report"):
        evaluator = sub.add_parser(name)
        evaluator.add_argument("--run", required=True)
        evaluator.add_argument("--checkpoint")
        evaluator.add_argument("--seeds", type=int, nargs="+")
        evaluator.add_argument("--spatial", action="store_true")
        evaluator.add_argument("--max-seconds", type=int, default=600)
        evaluator.add_argument("--purpose", choices=("development_only", "research"), default="development_only")
        evaluator.add_argument("--execute", action="store_true")
    preview = sub.add_parser("preview")
    preview.add_argument("--run", required=True)
    preview.add_argument("--out", required=True)
    preview.add_argument("--episode", type=int, default=0)
    for name in ("rehearse", "resume", "report", "pause"):
        command = sub.add_parser(name)
        command.add_argument("--run", required=True)
        if name == "rehearse":
            command.add_argument("--task", choices=("cube_lift", "cube_place"), default="cube_place")
            command.add_argument("--count", type=int, default=2)
            command.add_argument("--seed", type=int, default=700000)
            command.add_argument("--render", action="store_true")
            command.add_argument("--max-seconds", type=int, default=120)
            command.add_argument("--pause-after", type=int)
            command.add_argument("--resource-scope", choices=("shared_project", "manipulation_lab"), default="shared_project")
            command.add_argument("--reset-profile", choices=("default", "c3_x_offset_v1", "m1_transport_v1"), default="default")
    args = parser.parse_args()
    from .storage import ROOT, inside, read_json, verify_assets, write_json
    from .runtime import preflight, stop_path
    if args.command in ("monitor", "launch-menu"):
        from .tui import run_tui
        run_tui(args.plan, controls=args.command == "launch-menu", once=args.once)
        return 0
    elif args.command == "c3-pilot":
        from .c3_pilot import run_console
        run_console(once=args.once)
        return 0
    elif args.command == "c3-report":
        from .c3_home_report import write_home_report
        result = write_home_report()
    elif args.command == "r1-pilot":
        from .r1_pilot import run_console
        run_console(once=args.once)
        return 0
    elif args.command == "r1-report":
        from .r1_pilot import write_r1_report
        result = write_r1_report()
    elif args.command == "r2-pilot":
        from .r2_pilot import run_console
        run_console(once=args.once)
        return 0
    elif args.command == "r2-report":
        from .r2_pilot import write_r2_report
        result = write_r2_report()
    elif args.command == "r3-pilot":
        from .r3_pilot import run_console
        run_console(once=args.once)
        return 0
    elif args.command == "r3-report":
        from .r3_pilot import write_r3_report
        result = write_r3_report()
    elif args.command == "c4-dose":
        if args.launch:
            from .c4_dose import run_ladder
            result = run_ladder()
        else:
            from .c4_dose import run_console
            run_console(once=args.once)
            return 0
    elif args.command == "sampling-monitor":
        from .tui import run_sampling_tui
        run_sampling_tui(args.spec, once=args.once)
        return 0
    elif args.command == "compare-sampling":
        import sys
        sys.path.insert(0, str(ROOT / "scripts"))
        from compare_sampling_arms import compare_sampling_arms
        result = compare_sampling_arms(args.uniform_run, args.balanced_run, args.spec, args.out)
    elif args.command in ("estimate", "operator-status"):
        if args.command == "estimate":
            from .operator import load_plan
            from .estimates import estimate
            result = estimate(load_plan(args.plan))
        else:
            from .tui import snapshot
            result = snapshot(args.plan)
    elif args.command == "operator-launch":
        if not args.execute:
            parser.error("Explicit operator execution required")
        from .operator import launch, CORE, STAGES
        result = launch(args.plan, CORE if args.stage == "core" else STAGES if args.stage == "full" else [args.stage])
    elif args.command in ("operator-worker", "operator-pause", "operator-resume"):
        from .operator import worker, pause, resume
        result = {"operator-worker": worker, "operator-pause": pause, "operator-resume": resume}[args.command](args.operation)
    elif args.command == "compare":
        from .evaluation import compare
        from .runtime import RunLock
        with RunLock(inside(args.out)):
            result = compare(args.before, args.after)
            write_json(inside(args.out), result)
    elif args.command == "collect":
        if not args.execute:
            parser.error("collect requires --execute after user launch authorization")
        from .runner import rehearse
        from .specs import TaskSpec
        c = read_json(inside(args.config))
        if not {"run", "task", "seeds", "max_seconds"} <= set(c) or set(c) - {"run", "task", "seeds", "max_seconds", "reset_profile"}:
            parser.error("Unexpected collection config keys")
        result = rehearse(c["run"], TaskSpec(task=c["task"]), seeds=c["seeds"], render=True,
                          purpose="research", max_seconds=c["max_seconds"],
                          reset_profile=c.get("reset_profile", "default"))
    elif args.command in ("prepare-data", "audit-data"):
        from .dataset import build_dataset, verify_dataset
        if args.command == "prepare-data":
            result = build_dataset(args.runs, args.out, split_seed=args.split_seed, resume=args.resume,
                                   resource_scope=args.resource_scope)
        else:
            bundle = verify_dataset(args.dataset)
            result = {"verified": True, "purpose": bundle["purpose"], "episodes": len(bundle["episodes"]),
                      "splits": {k: len(v) for k, v in bundle["splits"].items()}, "coverage": bundle["coverage"]}
    elif args.command in ("train", "train-resume"):
        from .learning import TrainSpec, train
        if args.command == "train-resume":
            manifest = read_json(inside(args.run) / "manifest.json")
            c, dataset = manifest["identity"]["training"], manifest["identity"]["dataset"]
        else:
            if not args.config or not args.dataset:
                parser.error("train requires --config and --dataset")
            c, dataset = read_json(inside(args.config)), args.dataset
        spec = TrainSpec(**c)
        if spec.purpose == "research" and not args.execute:
            parser.error("Research training requires --execute after user launch authorization")
        result = train(args.run, dataset, spec, resume=args.command == "train-resume", pause_after=args.pause_after)
    elif args.command in ("evaluate", "evaluate-resume", "evaluation-report"):
        from .evaluation import evaluate, eval_report
        if args.command == "evaluation-report":
            result = eval_report(args.run)
        elif args.command == "evaluate-resume":
            manifest = read_json(inside(args.run) / "manifest.json")
            if manifest["identity"]["purpose"] == "research" and not args.execute:
                parser.error("Research evaluation requires --execute after launch authorization")
            result = evaluate(args.run, manifest["identity"]["checkpoint_path"], list(dict.fromkeys(manifest["seeds"])),
                              spatial=len(manifest["identity"]["conditions"]) > 1, resume=True,
                              max_seconds=manifest["identity"]["max_seconds"], purpose=manifest["identity"]["purpose"])
        else:
            if not args.checkpoint or not args.seeds:
                parser.error("evaluate requires --checkpoint and --seeds")
            if args.purpose == "research" and not args.execute:
                parser.error("Research evaluation requires --execute after launch authorization")
            result = evaluate(args.run, args.checkpoint, args.seeds, spatial=args.spatial, max_seconds=args.max_seconds, purpose=args.purpose)
    elif args.command == "verify-assets":
        result = verify_assets()
    elif args.command in ("status", "preflight"):
        result = {"root": str(ROOT), "stage": "data_act_evaluation", "training_implemented": True,
                  "assets": verify_assets(), "runtime": preflight(render=getattr(args, "render", False))}
    elif args.command == "preview":
        from .preview import export_preview
        result = export_preview(args.run, args.out, args.episode)
    elif args.command == "pause":
        path = stop_path(args.run)
        if not path.exists():
            write_json(path, {"reason": "operator"})
        result = {"stop": str(path)}
    else:
        from .runner import rehearse, report
        from .specs import TaskSpec
        if args.command == "report":
            result = report(args.run)
        elif args.command == "resume":
            manifest = read_json(inside(args.run) / "manifest.json")
            result = rehearse(args.run, TaskSpec(**manifest["identity"]["spec"]), seeds=manifest["seeds"],
                              render=manifest["identity"]["render"], resume=True, clear_stop=True,
                              max_seconds=manifest["max_seconds"], purpose=manifest["identity"]["purpose"],
                              resource_scope=manifest["identity"].get("resource_scope", "shared_project"),
                              reset_profile=manifest["identity"].get("reset_profile", "default"))
        else:
            result = rehearse(args.run, TaskSpec(task=args.task), seeds=range(args.seed, args.seed + args.count),
                              render=args.render, max_seconds=args.max_seconds, pause_after=args.pause_after,
                              resource_scope=args.resource_scope, reset_profile=args.reset_profile)
    print(json.dumps(result, indent=2, allow_nan=False))
    if args.command in ("rehearse", "resume") and result["complete"] < result["expected"]:
        return 3
    if args.command in ("train", "train-resume", "evaluate", "evaluate-resume") and not result["complete"]:
        return 3
    if args.command == "operator-worker":
        return 0 if result["status"] == "COMPLETE" else 3 if result["status"] == "PAUSED" else 1
    return 0


if __name__ == "__main__":
    from .runtime import PauseRequested, install_stop_handlers
    install_stop_handlers()
    try:
        raise SystemExit(main())
    except PauseRequested as exc:
        print(json.dumps({"status": "PAUSED", "reason": str(exc)}))
        raise SystemExit(3)
