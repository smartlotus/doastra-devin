"""No provider, CUDA, MuJoCo or real roots; counterexamples exercise boundaries."""
import ast
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from .contract import validate_matrix, case_id, digest, make_scope
from .execution import run_phase, immutable, classify

REG=dict(contract_id='registration',optimizer_seeds=[886101,886102,886103],development_roots=list(range(941000,941020)),confirmation_roots=list(range(942000,942040)))

REG['contract_id']=digest({k:v for k,v in REG.items() if k!='contract_id'})


def fixture():
    from research.b1_remaining_kaggle_20261025.paired_evaluation001.prepare import matrix
    cases={case_id(r['model_id'],r['root']):dict(r,disposition='NOT_RUN_ADMITTED',inference_seed=1000000+r['root'],exposure_evidence_sha256='exposure') for r in matrix(REG)}
    cases[case_id('dose30_seed886101',941001)]['disposition']='RETAINED_NO_REPLAY'
    models={f'dose{d}_seed{s}':dict(item=dict(id=f'dose{d}_seed{s}',dose=d,seed=s)) for s in REG['optimizer_seeds'] for d in (30,120)}
    c=dict(schema='doastra.b1.native_matrix.v1',status='FROZEN_ADMITTED_MATRIX',registration_contract_id=REG['contract_id'],cases=cases,models=models,
        analysis_sha256='analysis',native_template_sha256='native',original_single_scope_sha256='single',historical_cost_evidence_sha256='old',native_source_files={},
        execution_deployment=dict(contract_id='execution',manifest_sha256='manifest'),
        budget=dict(max_new_cases=359,max_new_native_seconds=64620,historical_native_seconds=180,max_total_native_seconds=64800))
    seal(c);return c


def seal(c):c['contract_id']=digest({k:v for k,v in c.items() if k!='contract_id'})


class MatrixTests(unittest.TestCase):
    def test_all360_and_separate_phases(self):
        c=fixture();rows=validate_matrix(c,REG)
        self.assertEqual(len(rows),360)
        self.assertEqual(sum(r['phase']=='development' for r in rows.values()),120)
        self.assertEqual(sum(r['phase']=='confirmation' for r in rows.values()),240)

    def test_missing_cell_or_model_rejected(self):
        for section in ('cases','models'):
            c=fixture();c[section].pop(next(iter(c[section])));seal(c)
            with self.assertRaises(ValueError):validate_matrix(c,REG)

    def test_historical_case_cannot_replay(self):
        c=fixture();c['cases'][case_id('dose30_seed886101',941001)]['disposition']='NOT_RUN_ADMITTED';seal(c)
        with self.assertRaisesRegex(ValueError,'replayed'):validate_matrix(c,REG)

    def test_old_cost_and_case_caps(self):
        for budget_key,value in [('max_total_native_seconds',64620),('max_new_cases',360),('max_new_native_seconds',float('inf'))]:
            c=fixture();c['budget'][budget_key]=value
            if value==float('inf'):
                with self.assertRaises(ValueError):seal(c)
            else:
                seal(c)
                with self.assertRaises(ValueError):validate_matrix(c,REG)

    def test_case_unknown_never_false(self):
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(classify(td,1)['status'],'TECHNICAL_UNKNOWN')
            out=Path(td)/'native';out.mkdir()
            immutable(out/'WORKER_RESULT.json',dict(status='TECHNICAL_UNKNOWN_NO_REPLAY',opened=True))
            self.assertIsNone(classify(td,2)['full_success'])

    def test_unresolved_attempt_stops_without_hooks(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);case=root/'some_case';case.mkdir()
            immutable(case/'STARTED.json',dict(reserved_native_seconds=180))
            with self.assertRaisesRegex(RuntimeError,'Unresolved'):
                run_phase(fixture(),REG,root,'development',object())

    def test_closed_technical_failure_does_not_resume(self):
        from .contract import sha
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);case=root/'some_case';case.mkdir()
            immutable(case/'STARTED.json',dict(reserved_native_seconds=180))
            immutable(case/'FINISHED.json',dict(status='TECHNICAL_UNKNOWN'))
            immutable(case/'DURABLE.json',dict(finished_sha256=sha(case/'FINISHED.json')))
            with self.assertRaisesRegex(RuntimeError,'Prior technical'):
                run_phase(fixture(),REG,root,'development',object())

    def test_worker_action_loop_matches_original_ast(self):
        # Entire 240-control loop must retain exact original action semantics.
        here=Path(__file__).resolve();original=here.parents[4]/'research/b1_formal30_20261024/native_worker.py'
        def loop(path):
            tree=ast.parse(path.read_text())
            return next(n for n in ast.walk(tree) if isinstance(n,ast.For) and isinstance(n.iter,ast.Call) and isinstance(n.iter.func,ast.Name) and n.iter.func.id=='range' and n.iter.args and isinstance(n.iter.args[0],ast.Constant) and n.iter.args[0].value==240)
        self.assertEqual(ast.dump(loop(original)),ast.dump(loop(here.with_name('worker.py'))))

    def test_execute_order_and_cross_phase_shared_budget(self):
        c=fixture();c['budget']['max_new_cases']=1;seal(c)
        events=[]
        with tempfile.TemporaryDirectory() as td:
            directory=Path(td)/'ledger';bases=Path(td)/'bases';bases.mkdir()
            class Hooks:
                def prepare(self,key,case):
                    base=bases/key
                    if not base.exists():
                        base.mkdir();immutable(base/'NATIVE_CONTRACT.json',dict(case_id=key,matrix_contract_id=c['contract_id'],technical_native_seconds_cap=180,audit_seconds=30,pack_seconds=40))
                    return base
                def reserve(self,started,base):events.append('reserve')
                def run(self,command,base,bound):
                    events.append('run');assert command[1:3]==['-m','research.b1_remaining_kaggle_20261025.paired_evaluation001.native_matrix001.worker'];assert bound==250
                    return 0
                def persist(self,base,finished):events.append('persist')
            with patch('research.b1_remaining_kaggle_20261025.paired_evaluation001.native_matrix001.contract.validate_case'), patch('research.b1_remaining_kaggle_20261025.paired_evaluation001.native_matrix001.execution.classify',return_value=dict(status='VALID',full_success=False,termination='CONTROL_CAP')):
                rows=run_phase(c,REG,directory,'development',Hooks())
                self.assertEqual(len(rows),1)
                self.assertEqual(events,['reserve','run','persist'])
                self.assertEqual(run_phase(c,REG,directory,'confirmation',Hooks()),[])
                self.assertEqual(events,['reserve','run','persist'])

    def test_real_template_confirmation_scope_keeps_caps(self):
        from .contract import read
        root=Path(__file__).resolve().parents[4]
        template=read(root/'reports/branch1_student_one_20261022/CONTRACT.json')
        single=read(root/'reports/project_review_merged_20261021/B1_FIRST_FORMAL30_STUDENT_SCOPE_20261023.json')
        c=fixture()
        for m in c['models'].values():m.update(model_sha256='weights',shared_stats_sha256='stats',data_contract_id='data',inference_contract_id='inference')
        c['checkpoint_sha256']={key:'checkpoint' for key in c['models']};seal(c)
        scope=make_scope(c,REG,case_id('dose120_seed886103',942039),template,single,{})
        self.assertEqual(scope['caps'],single['student_delivery']['caps'])
        self.assertEqual(scope['technical_native_seconds_cap'],180)
        self.assertEqual(scope['phase'],'confirmation')
        self.assertEqual(scope['root'],942039)
        self.assertEqual(scope['max_controls'],240)
        with self.assertRaisesRegex(ValueError,'No replay'):
            make_scope(c,REG,case_id('dose30_seed886101',941001),template,single,{})

    def test_prepared_case_from_other_matrix_rejected_before_reserve(self):
        c=fixture()
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);base=root/'case';base.mkdir()
            key=next(iter(c['cases']))
            immutable(base/'NATIVE_CONTRACT.json',dict(case_id=key,matrix_contract_id='other'))
            class Hooks:
                def prepare(self,*args):return base
                def reserve(self,*args):raise AssertionError('Must not reserve foreign contract')
            with patch('research.b1_remaining_kaggle_20261025.paired_evaluation001.native_matrix001.contract.validate_case'):
                with self.assertRaisesRegex(ValueError,'contract'):
                    run_phase(c,REG,root/'ledger','development',Hooks())

    def test_atomic_duplicate_preserves_original(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'record.json';immutable(p,dict(value=1))
            with self.assertRaises(FileExistsError):immutable(p,dict(value=2))
            self.assertIn('1',p.read_text())


if __name__=='__main__':unittest.main()
