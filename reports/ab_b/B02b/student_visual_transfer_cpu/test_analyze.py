"""Small synthetic fixtures only; never load original CUTs or student outputs."""
import copy
import io
import json
from pathlib import Path
import tarfile
import unittest
import numpy as np
import analyze as a


def fixture(absent=False, gap=False):
    models = {}
    for key, n in (('action_model', 9), ('visual_model', 15)):
        coefficients = np.zeros((n, 3)); coefficients[0, 2] = .002 if key == 'visual_model' else 0.
        models[key] = dict(coefficients=coefficients.tolist(), training_roots=24, training_windows=945)
    visual = dict(schema='ab-b-historical-visual-transport-v2', comparisons=dict(own_adjacent=models))
    bindings = dict(schema='ab-b-student-visual-transfer-bindings-v1', roots=[], source_contract_id='test',
                    models_sha256=a.sha256(a.canonical(models)).hexdigest(), action_bounds_m=[[.075,-.17],[.39,.17]])
    members = {}
    for i in range(4):
        name = 'fixture-'+str(i); t = 6
        root = dict(root_id=name, reset_seed=i, cut_after_executed_control=t,
                    physical_root_sha256='root'+str(i), recorded_error_plateau_first_control=1)
        bindings['roots'].append(root)
        image = np.zeros((2,224,224,3), dtype=np.uint8)
        if not (absent and i == 0):
            image[:,10:20,10:20] = [0,180,0]
        image[:,30:40,30:40] = [200,200,0]
        joints = np.zeros((2,5),dtype=np.float64)
        frames = [dict(cam_top=image[j],cam_side=image[j],**dict(zip(a.serving.STATE_NAMES,joints[j]))) for j in range(2)]
        _, identity = a.serving.prepare_history(*frames,previous_step=5,current_step=6)
        mjdata = np.arange(8,dtype=np.uint8); integration=np.arange(3,dtype=np.float64)
        meta=dict(schema='ab-b-so100-native-cut-v1',binding='test',step=6,horizon=1000,input_sha256=identity,native_sha256=a.sha256(mjdata.tobytes()).hexdigest())
        buffer=io.BytesIO()
        np.savez_compressed(buffer,metadata=np.asarray(json.dumps(meta)),mjdata=mjdata,integration=integration,
                            pending=np.empty((0,2),dtype=np.float32),joints=joints,cam_top=image,cam_side=image)
        members[name+'_CUT.npz']=buffer.getvalue()
        states=[dict(kind='reset',step=0,physical_root_sha256=root['physical_root_sha256'],dxy_m=.05)]
        # Every action stays float32-exact; nonconstant commands exercise alignment/features.
        for step in range(1,7):
            action=np.asarray([.1+step*.001,0],dtype=np.float32).tolist()
            states.append(dict(kind='control',step=step,action=action,success=False,truncated=False,dxy_m=.05,
                               observation_sha256=identity,integration_sha256=a.array_hash(integration)))
        if gap and i==0:states[3]['step']=2
        members[name+'_DIAGNOSTIC_TRACE.jsonl']=('\n'.join(json.dumps(x) for x in states+[dict(kind='branch',arm='fte6')])+'\n').encode()
    raw_buffer=io.BytesIO()
    with tarfile.open(fileobj=raw_buffer,mode='w') as archive:
        for name, body in members.items():
            item=tarfile.TarInfo(name);item.size=len(body);archive.addfile(item,io.BytesIO(body))
    raw=raw_buffer.getvalue()
    bindings['archive']=dict(a.proof(raw),members=[dict(path=k,**a.proof(v)) for k,v in members.items()])
    return raw,bindings,visual


class AuditTests(unittest.TestCase):
    def test_fixed_models_action_clock_and_neutral_false_positives(self):
        result=a.evaluate_archive(*fixture())
        self.assertEqual(result['visual']['nonneutral_on_true_neutral'],4)
        self.assertEqual(result['all_action']['progress_mae_mm'],0)
        self.assertEqual(result['visual']['progress_mae_mm'],2)
        row=result['roots'][0]
        self.assertEqual(row['action_steps'],list(range(1,7)))
        self.assertAlmostEqual(row['action_features'][1],float(np.float32(.101)))
        self.assertAlmostEqual(row['action_features'][3],float(np.float32(.106)))
        self.assertEqual(row['true_sign'],0)

    def test_abstention_stays_in_all_four_denominator(self):
        result=a.evaluate_archive(*fixture(absent=True))
        self.assertEqual(result['visual']['all_roots_denominator'],4)
        self.assertEqual(result['visual']['evaluated'],3)
        self.assertEqual(result['visual']['coverage'],.75)
        self.assertIsNone(result['roots'][0]['visual'])
        self.assertIsNotNone(result['roots'][0]['action'])

    def test_archive_and_model_tampering_rejected(self):
        raw,b,v=fixture()
        with self.assertRaisesRegex(ValueError,'full-byte'):a.evaluate_archive(raw+b'X',b,v)
        changed=copy.deepcopy(v);changed['comparisons']['own_adjacent']['visual_model']['coefficients'][0][2]=1.
        with self.assertRaisesRegex(ValueError,'models differ'):a.evaluate_archive(raw,b,changed)
        changed=copy.deepcopy(b);changed['archive']['members'][0]['sha256']='0'*64
        with self.assertRaisesRegex(ValueError,'member proof'):a.evaluate_archive(raw,changed,v)

    def test_missing_control_rejected(self):
        with self.assertRaisesRegex(ValueError,'clock differs'):a.evaluate_archive(*fixture(gap=True))

    def test_threshold_boundaries(self):
        self.assertEqual([a.sign(x) for x in (-.001,-.000999,0,.000999,.001)],[-1,0,0,0,1])


if __name__=='__main__':unittest.main()
