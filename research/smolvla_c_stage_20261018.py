"""Config repair evidence and targeted existing-data audit; no model execution."""
from __future__ import annotations
import ast
import copy
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import unittest
from research.smolvla_repair_20261018 import core as c

OUT=c.ROOT/'reports/smolvla_c_stage_20261018'


def dump(name,value):
    path=OUT/name
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf8') as f:json.dump(value,f,indent=2);f.write('\n')


def qualify():
    c.offline_environment()
    for name in ('TEMP','TMP','TMPDIR'):os.environ[name]=str(c.ROOT/'.runtime/tmp')
    started=time.monotonic()
    parent=json.loads((c.REPORT/'PREFLIGHT.json').read_text(encoding='utf8'))
    core_path=c.ROOT/'research/smolvla_repair_20261018/core.py'
    drift={path:expected for path,expected in parent['bound_files_sha256'].items() if c.file_sha(path)!=expected}
    if set(drift)!={str(core_path)}:raise RuntimeError('Unexpected parent-evidence drift: '+repr(drift))
    old=(OUT/'CORE_BEFORE.py').read_text(encoding='utf8')
    new=core_path.read_text(encoding='utf8')
    if c.file_sha(OUT/'CORE_BEFORE.py')!=drift[str(core_path)]:raise RuntimeError('Archived parent source mismatch')
    functions=lambda text:{n.name:ast.dump(n,include_attributes=False) for n in ast.parse(text).body if isinstance(n,ast.FunctionDef)}
    old_ast,new_ast=functions(old),functions(new)
    changed=[k for k in old_ast if old_ast[k]!=new_ast.get(k)]
    if set(changed)!={'repaired_config','require_qualification'}:raise RuntimeError('Unexpected function changes')
    # Loading, native policy class and corrected masked loss all inherit the
    # real previous execution evidence; do not rerun those expensive checks.
    assert all(old_ast[k]==new_ast[k] for k in ('load_pretrained','policy_class','masked_task_loss','canonical_batch','inference_batch'))
    suite=unittest.defaultTestLoader.discover(str(c.ROOT/'tests'),pattern='test_smolvla_config_c_stage_20261018.py')
    stream=io.StringIO()
    test_result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    (OUT/'CONFIG_TEST_LOG.txt').write_text(stream.getvalue(),encoding='utf8')
    if not test_result.wasSuccessful():raise RuntimeError(stream.getvalue())
    from lerobot.configs.policies import PreTrainedConfig
    cfg=c.repaired_config('cpu')
    config_dir=OUT/'config_chw_v1'
    if config_dir.exists():raise FileExistsError(config_dir)
    cfg.save_pretrained(config_dir)
    native_reload=PreTrainedConfig.from_pretrained(str(config_dir),local_files_only=True)
    c.validate_policy_features(native_reload)
    # Make a separately named corrected configuration for the trained artifact.
    # No weights copied/loaded and no historical checkpoint file is modified.
    checkpoint=c.ROOT/'runs/smolvla_training_smoke_20261018_v2/checkpoints/final_model'
    old_config_path=checkpoint/'config.json'
    saved_before=c.file_sha(old_config_path)
    trained=PreTrainedConfig.from_pretrained(str(checkpoint),local_files_only=True)
    for key in c.IMAGE_KEYS:trained.input_features[key]=copy.deepcopy(cfg.input_features[key])
    c.validate_policy_features(trained)
    trained_dir=OUT/'trained_config_chw_v1'
    if trained_dir.exists():raise FileExistsError(trained_dir)
    trained.save_pretrained(trained_dir)
    restored=PreTrainedConfig.from_pretrained(str(trained_dir),local_files_only=True)
    c.validate_policy_features(restored)
    assert c.file_sha(old_config_path)==saved_before
    config_evidence={'new_config':str(config_dir/'config.json'),'trained_config_revision':str(trained_dir/'config.json'),
        'parent_trained_checkpoint':str(checkpoint),'parent_config_sha256':saved_before,
        'revision_is_config_only_not_new_checkpoint':True,
        'raw_dataset_camera_shape':[224,224,3],
        'raw_dataset_axis_names':['channels','height','width'],
        'copy_passed_to_native_converter_names':['height','width','channels'],
        'policy_features':{k:list(restored.input_features[k].shape) for k in c.IMAGE_KEYS},
        'policy_feature_names_field':'No names field in native PolicyFeature; shape is CHW tensor contract',
        'dataset_metadata_modified':False,'historical_checkpoint_modified':False,
        'weight_load_retests':0,'optimizer_updates':0,'neural_forwards':0,'simulation_steps':0}
    dump('CONFIG_EVIDENCE.json',config_evidence)
    checks={'constructor_both_cameras':True,'native_save_reload_both_cameras':True,
            'legacy_hwc_checkpoint_rejected':True,'raw_metadata_unchanged':True,
            'unchanged_weight_loader_policy_and_loss_ast':True,'unchanged_parent_bound_inputs':True}
    evidence={'pass':True,'checks':checks,'tests_run':test_result.testsRun,'failures':len(test_result.failures),
              'errors':len(test_result.errors),'changed_existing_functions':changed,
              'new_functions':sorted(set(new_ast)-set(old_ast)),
              'elapsed_seconds':time.monotonic()-started,'no_expensive_retests':True}
    dump('CONFIG_TEST_RESULTS.json',evidence)
    bound_paths=[core_path,c.ROOT/'tests/test_smolvla_config_c_stage_20261018.py',Path(__file__).resolve(),
        OUT/'CONFIG_TEST_RESULTS.json',OUT/'CONFIG_EVIDENCE.json',config_dir/'config.json',trained_dir/'config.json']
    revision={'pass':True,'scope':'config CHW repair; unchanged empirical loading/training evidence inherited',
              'parent_ticket_sha256':c.file_sha(c.REPORT/'PREFLIGHT.json'),
              'superseded_files_sha256':drift,'bound_files_sha256':{str(p):c.file_sha(p) for p in bound_paths},
              'changes_not_covered':['No new model-load, optimizer update, rollout or performance result'],
              'pilot_execution_authorized':False}
    dump('CONFIG_QUALIFICATION.json',revision)
    c.require_qualification()
    print(json.dumps(evidence,indent=2))


if __name__=='__main__':qualify()
