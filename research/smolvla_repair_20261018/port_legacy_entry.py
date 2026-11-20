"""Reproduce the local minimal trainer port from the fingerprinted read-only source."""
from . import core as c


def render():
    source = c.SOURCE / 'work/pushT-so100/alpha/smolvla_train_clean.py'
    text = source.read_text(encoding='utf8')
    replacements = [
        ('WORKSPACE = Path(__file__).resolve().parents[3]',
         'from research.smolvla_repair_20261018 import core as repair\nrepair.offline_environment()\nWORKSPACE = repair.ROOT\nSOURCE = repair.SOURCE'),
        ('str(WORKSPACE / "work" / "pushT-so100" / "multi_policy" / "vqbet")',
         'str(SOURCE / "work" / "pushT-so100" / "multi_policy" / "vqbet")'),
        ('sys.path.insert(0, str(WORKSPACE / "work" / "pushT-so100" / "alpha"))', ''),
        ('OUT_ROOT = WORKSPACE / "work" / "outputs" / "alpha"', 'OUT_ROOT = WORKSPACE / "runs" / "smolvla_pretrained_adaptation"'),
        ('default=str(WORKSPACE / "work" / "data" / "so100-pusht")', 'default=str(repair.DATA)'),
        ('p.add_argument("--run-id", default="smolvla_40k_20260829")',
         'p.add_argument("--run-id", required=True)\n    p.add_argument("--contract", required=True)'),
        ('p.add_argument("--training-steps", type=int, default=40000)',
         'p.add_argument("--training-steps", type=int, required=True)'),
        ('args = parse_args()\n', 'args = parse_args()\n    contract = repair.validate_training_contract(args)\n    deadline = time.monotonic() + contract["seconds_limit"]\n'),
        ('run_dir = Path(args.output_dir) / args.run_id', 'run_dir = repair.local_output(Path(args.output_dir) / args.run_id)'),
        ('ds_meta = LeRobotDatasetMetadata(Path(args.data_path).absolute())', 'ds_meta = repair.metadata()'),
        ('cfg = SmolVLAConfig(input_features=in_f, output_features=out_f, device=str(device), **POLICY_KWARGS)',
         'cfg = repair.repaired_config(str(device))'),
        ('dataset = LeRobotDataset(str(Path(args.data_path).absolute()), delta_timestamps=delta_ts)',
         'dataset = LeRobotDataset("local/so100-pusht", root=repair.DATA, delta_timestamps=delta_ts, video_backend="pyav")'),
        ('"mode": "full_state_resume" if args.resume else "clean_from_scratch"',
         '"mode": "full_pretrained_pusht_adaptation_bounded_smoke"'),
        ('"pretrained_path": None,', '"pretrained_path": str(repair.BASE),\n                           "base_revision": repair.BASE_REVISION,\n                           "task_loss": "real_xy_dimensions_and_action_is_pad",'),
        ('policy = make_policy(cfg, ds_meta=ds_meta)',
         'policy, loading_report = repair.load_pretrained(str(device))\n    (run_dir / "PRETRAIN_LOAD.json").write_text(json.dumps(loading_report, indent=2), encoding="utf8")'),
        ('batch = pre(batch)', 'batch = pre(repair.canonical_batch(batch))'),
        ('for batch in loader:\n',
         'for batch in loader:\n                if time.monotonic() >= deadline:\n                    raise TimeoutError("Frozen smoke wall budget exhausted")\n                if (repair.ROOT / "STOP").exists():\n                    raise RuntimeError("User STOP: no next update")\n'),
    ]
    for old, new in replacements:
        if text.count(old) != 1:
            raise ValueError(f'Legacy source changed; port must be reviewed: {old}')
        text = text.replace(old, new, 1)
    header = ('# Local port of the read-only historical Alpha trainer.\n'
              '# Only separately authorized bounded smoke (1..10 updates); NOT launched by repair.\n'
              '# Resume/full training and exact data-cursor recovery remain unqualified.\n'
              '# Native architecture with strict full-base initialization and corrected task loss.\n')
    return header + text


if __name__ == '__main__':
    destination = c.ROOT / 'research/smolvla_repair_20261018/smolvla_train_clean.py'
    destination.write_text(render(), encoding='utf8')
