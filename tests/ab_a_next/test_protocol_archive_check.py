"""Mock accepted byte reader; finite32-slot metadata fixtures, no real archive."""
import copy
import hashlib
import importlib
import json
from pathlib import Path
import sys
import time
import unittest
from unittest.mock import patch


SOURCE = Path(__file__).resolve().parents[2]/'research/ab_a_next'
sys.path.insert(0,str(SOURCE))
checker = importlib.import_module('protocol_archive_check')
p = checker.sequence_protocol


def fixture():
    slots, rows, bodies = [], [], {}
    def put(name,value): bodies[name] = json.dumps(value,separators=(',',':')).encode()
    for root in range(1,17):
        for control in [7,65]:
            slot = dict(cut_id=f'a04-train-{root:02}-t{control:03}',root_id=f'a04-train-{root:02}',
                        order=len(slots),control=control,head=6101,source_id='fte6101')
            slots.append(slot)
            if root in (5,11) and control==65:
                rows.append(dict(slot=slot,cut_identity=None,features=None,label=None,
                    missing_reasons=['CAPTURE_ORIGINAL_NATIVE_FULL_SUCCESS'],branches={}))
                continue
            age = 1 if control==7 else 5
            old=dict(plan_id=f"capture_{slot['root_id']}:{control-age}",source_id='fte6101',
                queried_at=control-age,available_at=control-age,actions=[[.1+i*.01,0.] for i in range(6)])
            # Old unused lane0 is outside envelope: it must not exclude age1/5.
            old['actions'][0]=[.8,0.]
            new=dict(plan_id=f"{slot['cut_id']}:shared:{control}",source_id='fte6101',queried_at=control,
                     available_at=control,actions=[[.2+i*.01,0.] for i in range(6)])
            if root==1:new['actions'][3]=[.6,0.]
            queue=dict(old=old,new=new,pending_old_xy=old['actions'][age:])
            rng=dict(policy={'synthetic':root},ambient={'synthetic':'inert'})
            native=hashlib.sha256(slot['cut_id'].encode()).hexdigest()
            ci=dict(slot=slot,native_sha256=native,queue_sha256=p.identity(queue),rng_sha256=p.identity(rng),source_sha256='a'*64)
            features=[.15,0.]
            meta=dict(cut_identity=ci,queue=queue,rng=rng,features=features)
            put('CUT_'+slot['cut_id']+'.json',meta)
            # Dummy unparsed member proof, never NPZ deserialization.
            bodies['CUT_'+slot['cut_id']+'.npz']=slot['cut_id'].encode()
            rows.append(dict(slot=slot,cut_identity=ci,features=features,label=0,missing_reasons=[],branches={}))
    labels=dict(run_id=checker.RUN_ID,binding=checker.CONTRACT,rows=rows,
                feature_fields=['previous_action.x_m','previous_action.y_m'])
    put('PAIR_LABELS.json',labels)
    put('AB_A_PAIR_RESULT.json',dict(run_id=checker.RUN_ID,binding=checker.CONTRACT,pair_labels=labels))
    files=[dict(name=n,bytes=len(b),sha256=hashlib.sha256(b).hexdigest()) for n,b in bodies.items()]
    while len(files)<171:files.append(dict(name=f'unparsed_member_{len(files)}',bytes=1,sha256='b'*64))
    entry=dict(run_id=checker.RUN_ID,contract=checker.CONTRACT,expected_slots=slots,
        uploaded=dict(bytes=checker.ARCHIVE_BYTES,sha256=checker.ARCHIVE_SHA256),files=files)
    return entry,bodies


class ProtocolArchiveTests(unittest.TestCase):
    def run_check(self,entry,bodies):
        with patch.object(checker,'read_archive',return_value=bodies) as reader:
            result=checker.check(Path('not-a-real-archive'),entry,time.monotonic()+20)
            reader.assert_called_once()
            return result

    def test_all32_original_order_two_missing_and30_real_metadata_conversions(self):
        entry,bodies=fixture();result=self.run_check(entry,bodies)
        self.assertEqual((result['planned_slots'],result['materialized_cuts'],result['parent_missing']),(32,30,2))
        self.assertEqual([r['cut_id'] for r in result['rows']],[s['cut_id'] for s in entry['expected_slots']])
        self.assertLess(len(json.dumps(result).encode()),128*1024)
        self.assertEqual(result['new_Y_labels'],0)
        for row in result['rows']:
            if not row['schedules']:continue
            self.assertEqual(len(row['schedules']),3)
            self.assertIn(':',row['old_plan_id'])
            self.assertEqual(row['hold_status'],'CONDITIONAL_UNQUALIFIED')
            self.assertEqual(row['remaining'],5 if row['control']==7 else 1)
            if row['remaining']==1:self.assertTrue(row['new_equals_first_actions'])
            for schedule in row['schedules']:
                self.assertEqual(len(schedule['candidate_actions']),6)
                self.assertEqual([x[0] for x in schedule['lane_control_identity']],list(range(row['control'],row['control']+6)))

    def test_future_refusal_retained_and_unused_illegal_lane_does_not_exclude(self):
        entry,bodies=fixture();result=self.run_check(entry,bodies)
        first=result['rows'][0]
        byarm={x['arm']:x for x in first['schedules']}
        self.assertIsNone(byarm[p.COMPLETE_OLD_TAIL]['first_candidate_refusal_offset'])
        self.assertEqual(byarm[p.COMPLETE_NEW_PREFIX]['first_candidate_refusal_offset'],3)
        self.assertEqual(byarm[p.COMPLETE_NEW_PREFIX]['cursor']['next_offset'],3)
        self.assertEqual(byarm[p.COMPLETE_NEW_PREFIX]['candidate_actions'][3],(.6,0.))
        self.assertEqual(byarm[p.COMPLETE_OLD_TAIL]['synthetic_committed_offsets'],6)

    def test_wrong_run_archive_or_expected_order_rejected(self):
        entry,bodies=fixture()
        variants=[]
        bad=copy.deepcopy(entry);bad['run_id']='wrong';variants.append(bad)
        bad=copy.deepcopy(entry);bad['uploaded']['sha256']='a'*64;variants.append(bad)
        bad=copy.deepcopy(entry);bad['expected_slots'][0],bad['expected_slots'][1]=bad['expected_slots'][1],bad['expected_slots'][0];variants.append(bad)
        for bad in variants:
            with self.assertRaises(ValueError):self.run_check(bad,bodies)

    def test_wrong_cut_member_hash_or_native_pointer_rejected(self):
        entry,bodies=fixture()
        for name in ['CUT_a04-train-01-t007.json','CUT_a04-train-01-t007.npz']:
            bad=copy.deepcopy(entry)
            next(x for x in bad['files'] if x['name']==name)['sha256']='c'*64
            with self.subTest(name=name),self.assertRaises(ValueError):self.run_check(bad,bodies)

    def test_queue_rng_and_cut_metadata_tamper_rejected(self):
        entry,bodies=fixture();name='CUT_a04-train-01-t007.json'
        for key in ['rng','queue','cut_identity']:
            bad=copy.deepcopy(entry);bb=dict(bodies);meta=json.loads(bb[name])
            if key=='rng':meta[key]['policy']['synthetic']=999
            elif key=='queue':meta[key]['old']['plan_id']='tampered:1'
            else:meta[key]['slot']['control']=8
            bb[name]=json.dumps(meta).encode()
            proof=next(x for x in bad['files'] if x['name']==name)
            proof.update(bytes=len(bb[name]),sha256=hashlib.sha256(bb[name]).hexdigest())
            with self.subTest(key=key),self.assertRaises(ValueError):self.run_check(bad,bb)


if __name__=='__main__':unittest.main()
