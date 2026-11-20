"""CPU-only regression for versioned keyframe-time audit; no native imports."""
from pathlib import Path
import importlib.util,json,tempfile,unittest
import numpy as np
from research.q1_sync.common import ROOT,read,write,sha,array_sha
from research.q1_sync.post_capture_verify import verify
spec=importlib.util.spec_from_file_location('q1_fixture_source',ROOT/'tests/test_q1_sync_implementation.py')
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)

def timeshift(run,c,offset):
    scene=run/'scene_fixture.xml';scene.write_text('<mujoco><keyframe><key time="'+str(offset)+'"/></keyframe></mujoco>',encoding='utf8')
    c.update(scene=str(scene),substeps=50,timestep=.002)
    with np.load(run/'snapshots.npz',allow_pickle=False) as z:arrays={k:z[k].copy() for k in z.files}
    m=read(run/'Q1_RAW_MANIFEST.json')
    def expected(old):
        value=offset
        for _ in range(round(float(old)*10)*50):value+=.002
        return value
    for k,v in arrays.items():
        if k.endswith('/time_state') or (v.dtype==np.float64 and v.shape==(m['state_size'],)):
            v.flat[0]=expected(v.flat[0])
    with (run/'snapshots.npz').open('wb') as f:np.savez_compressed(f,**arrays)
    def refs(x):
        if isinstance(x,dict):
            if {'key','sha256','shape','dtype'}<=set(x):x['sha256']=array_sha(arrays[x['key']])
            else:
                for value in x.values():refs(value)
        elif isinstance(x,list):
            for value in x:refs(value)
    for name in ['events.json','frames.json','operations.json','checkpoints.json']:
        value=read(run/name)
        if name in ['events.json','frames.json']:
            for e in value:e['sim_time']=expected(e['sim_time'])
        refs(value);write(run/name,value,True);m['files_sha256'][name]=sha(run/name)
    m['files_sha256']['snapshots.npz']=sha(run/'snapshots.npz');write(run/'Q1_RAW_MANIFEST.json',m,True)

class TimeAuditTests(unittest.TestCase):
    def setUp(self):
        folder=ROOT/'.runtime/q1_sync_fixtures';folder.mkdir(parents=True,exist_ok=True)
        self.temp=tempfile.TemporaryDirectory(dir=folder);self.run=Path(self.temp.name);self.c=base.fixture(self.run)
    def tearDown(self):
        assert (ROOT/'.runtime/q1_sync_fixtures').resolve() in self.run.resolve().parents
        self.temp.cleanup()
    def test_nonzero_keyframe_and_repeated_addition_pass_without_native(self):
        timeshift(self.run,self.c,76.026)
        with self.assertRaisesRegex(ValueError,'Simulation time'):base.verify(self.run,self.c,False)
        v=verify(self.run,self.c);self.assertEqual(v['status'],'PASS_EVIDENCE_INTEGRITY');self.assertFalse(v['native_qualification_claim']);self.assertEqual(v['reset_time_from_pinned_XML'],76.026)
    def test_zero_time_fixture_still_passes(self):
        timeshift(self.run,self.c,0.)
        self.assertEqual(verify(self.run,self.c)['status'],'PASS_EVIDENCE_INTEGRITY')
    def test_changed_reset_origin_rejected_with_consistent_raw_hashes(self):
        timeshift(self.run,self.c,76.026)
        (self.run/'scene_fixture.xml').write_text('<mujoco><keyframe><key time="76.027"/></keyframe></mujoco>',encoding='utf8')
        with self.assertRaisesRegex(ValueError,'Simulation time'):verify(self.run,self.c)
    def test_observer_time_drift_rejected_after_rehash(self):
        timeshift(self.run,self.c,76.026);events=read(self.run/'events.json');events[1]['sim_time']+=.002;base.rewrite_raw(self.run,'events.json',events)
        with self.assertRaisesRegex(ValueError,'Simulation time'):verify(self.run,self.c)

if __name__=='__main__':unittest.main()
