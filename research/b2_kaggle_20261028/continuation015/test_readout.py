"""Synthetic JSON-only evidence tests. No provider/native execution or tickets."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('b2_readout015', HERE/'readout.py')
reader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reader)
REPORT = reader.ROOT/'reports/project_status_20261028/b2_continuation015'


def save(path, value):
    path.write_text(json.dumps(value, sort_keys=True, allow_nan=False)+'\n', encoding='utf8')


class Tests(unittest.TestCase):
    def fixture(self, unit_index=1):
        path = Path(tempfile.mkdtemp(prefix='synthetic_json_only_', dir=REPORT))
        (path/'SYNTHETIC_ONLY').write_text('JSON consumer fixture; no native/provider evidence.')
        plan = reader.source_plan()
        unit = plan['units'][unit_index]
        identity = dict(test_only='SYNTHETIC_JSON_UNIT_NOT_A_NATIVE_RUN')
        initial = copy.deepcopy(plan['inputs'][0]['initial_state_reference'])
        before = {k: copy.deepcopy(initial[k]) for k in ('object_pose','goal_pose','ee_pose','time')}
        before.update(linear_speed=0., angular_speed=0., fixed_contact=False,
                      moving_contact=False, table_contact=True, jaw_open=True)
        arrays = {k:[copy.deepcopy(before[k])] for k in (*reader.core.FIELDS,'time')}
        proposals, steps = [], []
        for i in range(1,6):
            after = copy.deepcopy(before)
            after.update(time=i/10, fixed_contact=True, moving_contact=True,
                         jaw_open=False, table_contact=False)
            after['object_pose'][2] = .05
            for k in arrays:
                arrays[k].append(copy.deepcopy(after[k]))
            diag = reader.core.predicates(arrays,i,plan['task_spec'])
            phase='b2_stationary_hold5' if unit['arm']=='stationary_hold5' else 'lift'
            proposal = dict(accepted_before=i-1, phase_before=phase,
                phase_after_query=phase,action=[0.,0.,0.,1.],
                target_before=[1.,2.,3.],before=copy.deepcopy(before))
            step = {k:copy.deepcopy(v) for k,v in proposal.items() if k!='accepted_before'}
            step.update(accepted_step=i, after=copy.deepcopy(after), target_after=[1.,2.,3.], predicate=diag)
            steps.append(step)
            proposals.append(proposal)
            before=after
        proposals.append(dict(proposals[-1],accepted_before=5))
        for name,value in [('INITIAL.json',initial),('episode.json',dict(
                unit=unit,steps=5,source='simulation_expert',synthetic=False,
                success=False,predicate=diag,termination='policy_failure'))]:
            save(path/name,value)
        for name,rows in [('ACCEPTED_STEPS.jsonl',steps),('PROPOSALS.jsonl',proposals)]:
            (path/name).write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf8')
        np.savez_compressed(path/'trace.npz',**{k:np.asarray(v) for k,v in arrays.items()})
        manifest=dict(identity_hash=hashlib.sha256((json.dumps(identity,sort_keys=True,allow_nan=False)+'\n').encode()).hexdigest(),
                      identity=dict(spec=plan['task_spec'],render=True,source='simulation_expert'))
        save(path/'manifest.json',manifest)
        episode=reader.read(path/'episode.json')
        episode.update(identity=manifest['identity_hash'],trace_sha256=reader.sha(path/'trace.npz'))
        save(path/'episode.json',episode)
        commit=dict(unit=unit,identity=identity,synthetic=False,initial=initial,
                    files={name:reader.sha(path/name) for name in reader.REQUIRED})
        save(path/'COMMITTED.json',commit)
        return path,unit,identity,plan

    def check(self, fixture):
        return reader.unit_readout(*fixture)

    def rewrite_committed(self, fixture, name, value):
        path=fixture[0]
        save(path/name,value)
        commit=reader.read(path/'COMMITTED.json')
        commit['files'][name]=reader.sha(path/name)
        save(path/'COMMITTED.json',commit)

    def test_accepted_five_hold_frames_and_rejected_proposal(self):
        result=self.check(self.fixture())
        self.assertTrue(result['stable_lift5'])
        self.assertFalse(result['full_place'])
        self.assertEqual(result['hold_accepted_ticks'],5)
        self.assertEqual(result['accepted_controls'],5)

    def test_damaged_raw_bytes_refuse(self):
        fixture=self.fixture()
        (fixture[0]/'trace.npz').write_bytes(b'TAMPER')
        with self.assertRaisesRegex(ValueError,'COMMITTED_BYTES_DRIFT'):
            self.check(fixture)

    def test_zero_accepted_policy_failure_not_invented_unknown(self):
        fixture=self.fixture()
        path=fixture[0]
        truth=reader.core.load_truth(path/'trace.npz')
        truth={k:v[:1] for k,v in truth.items()}
        np.savez_compressed(path/'trace.npz',**{k:np.asarray(v) for k,v in truth.items()})
        proposal=reader.lines(path/'PROPOSALS.jsonl')[0]
        save(path/'PROPOSALS.jsonl',proposal)
        episode=reader.read(path/'episode.json')
        episode.update(steps=0,predicate=reader.core.predicates(truth,0,fixture[3]['task_spec']),trace_sha256=reader.sha(path/'trace.npz'))
        save(path/'episode.json',episode)
        commit=reader.read(path/'COMMITTED.json')
        commit['files']={k:reader.sha(path/k) for k in reader.REQUIRED if k!='ACCEPTED_STEPS.jsonl'}
        save(path/'COMMITTED.json',commit)
        result=self.check(fixture)
        self.assertFalse(result['stable_lift5'])
        self.assertEqual(result['accepted_controls'],0)

    def test_synthetic_commit_and_wrong_initial_refuse(self):
        for field,value in [('synthetic',True),('initial',{})]:
            fixture=self.fixture()
            commit=reader.read(fixture[0]/'COMMITTED.json')
            commit[field]=value
            save(fixture[0]/'COMMITTED.json',commit)
            with self.assertRaises(ValueError):
                self.check(fixture)

    def test_predicate_disagreement_refuses_even_if_rehashed(self):
        fixture=self.fixture()
        episode=reader.read(fixture[0]/'episode.json')
        episode['predicate']['stable_lift5']=False
        self.rewrite_committed(fixture,'episode.json',episode)
        with self.assertRaisesRegex(ValueError,'PREDICATE_DISAGREEMENT'):
            self.check(fixture)

    def test_phase_action_clock_and_target_disagreement_refuse(self):
        for key,value in [('action',[0.,0.,0.,0.]),('accepted_step',2),('target_after',[9.,2.,3.])]:
            fixture=self.fixture()
            steps=reader.lines(fixture[0]/'ACCEPTED_STEPS.jsonl')
            steps[0][key]=value
            path=fixture[0]/'ACCEPTED_STEPS.jsonl'
            path.write_text(''.join(json.dumps(s)+'\n' for s in steps),encoding='utf8')
            commit=reader.read(fixture[0]/'COMMITTED.json')
            commit['files'][path.name]=reader.sha(path)
            save(fixture[0]/'COMMITTED.json',commit)
            with self.assertRaises(ValueError):
                self.check(fixture)

    def rows(self):
        plan=reader.source_plan()
        return [dict(unit=u,status='COMMITTED_NATIVE_JSON_RECOMPUTED',stable_lift5=u['arm']=='stationary_hold5',full_place=False) for u in plan['units']],plan

    def test_registered_contrast_includes_full_denominator(self):
        rows,plan=self.rows()
        result=reader.contrast(rows,plan)
        self.assertEqual(result['full_denominator_difference'],1.)
        self.assertTrue(result['directional_support'])
        rows[0].update(full_place=True)
        self.assertFalse(reader.contrast(rows,plan)['directional_support'])

    def test_unknown_and_not_run_never_become_failures(self):
        rows,plan=self.rows()
        rows[0].update(status='UNKNOWN_NO_REPLAY',stable_lift5='UNKNOWN',full_place='UNKNOWN')
        rows[-1].update(status='NOT_RUN',stable_lift5='UNKNOWN',full_place='UNKNOWN')
        result=reader.contrast(rows,plan)
        self.assertEqual(result['complete_pairs'],2)
        self.assertEqual(result['full_denominator_difference'],'UNKNOWN')
        self.assertEqual(result['full_denominator_bounds'],[0.,1.])
        self.assertEqual(result['directional_support'],'UNKNOWN')

    def test_actual_directory_reader_preserves_partial_unknown_and_stop(self):
        fixture=self.fixture(unit_index=0)
        path,unit,_,plan=fixture
        run=path/'returned_run_fixture'
        run.mkdir()
        binding=dict(status='LAUNCH_ADMITTED',run='/kaggle/working/SYNTHETIC_TEST_ONLY',
            plan_sha256=reader.PLAN_SHA,freeze_sha256=reader.FREEZE_SHA)
        save(run/'EXECUTION_BINDING.json',binding)
        identity=dict(mode='native',run=binding['run'],plan_sha256=reader.PLAN_SHA,
            freeze_sha256=reader.FREEZE_SHA,binding_sha256=reader.sha(run/'EXECUTION_BINDING.json'))
        save(run/'OPENED.json',dict(identity=identity))
        (run/'STOP').write_text('SYNTHETIC_ONLY; preserve bytes')
        save(run/'UNKNOWN.json',dict(unit=plan['units'][1],reason='SYNTHETIC_TEST_ONLY'))
        directory=run/'units'/unit['unit_id']
        directory.mkdir(parents=True)
        for name in reader.REQUIRED:
            (directory/name).write_bytes((path/name).read_bytes())
        manifest=reader.read(directory/'manifest.json')
        manifest['identity_hash']=hashlib.sha256((json.dumps(identity,sort_keys=True,allow_nan=False)+'\n').encode()).hexdigest()
        save(directory/'manifest.json',manifest)
        episode=reader.read(directory/'episode.json')
        episode['identity']=manifest['identity_hash']
        save(directory/'episode.json',episode)
        commit=reader.read(path/'COMMITTED.json')
        commit.update(identity=identity,files={k:reader.sha(directory/k) for k in reader.REQUIRED})
        save(directory/'COMMITTED.json',commit)
        second=run/'units'/plan['units'][1]['unit_id']
        second.mkdir()
        save(second/'OPENED.json',dict(test='SYNTHETIC_ONLY'))
        before={str(p.relative_to(run)):reader.sha(p) for p in run.rglob('*') if p.is_file()}
        result=reader.analyze(run)
        self.assertEqual([r['status'] for r in result['units']][:3],
            ['COMMITTED_NATIVE_JSON_RECOMPUTED','UNKNOWN_NO_REPLAY','NOT_RUN'])
        self.assertEqual(result['contrast']['paired_roots_denominator'],4)
        self.assertEqual(result['contrast']['directional_support'],'UNKNOWN')
        self.assertTrue(result['stop_preserved'])
        self.assertEqual(before,{str(p.relative_to(run)):reader.sha(p) for p in run.rglob('*') if p.is_file()})


if __name__=='__main__':
    unittest.main(verbosity=2)
