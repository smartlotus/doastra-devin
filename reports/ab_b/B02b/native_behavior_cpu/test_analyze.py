"""Independent math verification rejects altered summaries and timeline semantics."""
import copy
import gzip
import importlib.util
import json
from pathlib import Path
import sys
import unittest


def load(name,file):
    loader=importlib.util.spec_from_file_location(name,Path(__file__).with_name(file))
    module=importlib.util.module_from_spec(loader);previous=list(sys.path)
    try:loader.loader.exec_module(module)
    finally:sys.path[:]=previous
    return module


a=load("behavior_independent_audit","analyze.py")
f=load("behavior_numeric_fixture","test_worker.py")


class AnalysisFixtures(unittest.TestCase):
    def test_display_pointer_cannot_contradict_original_episode(self):
        row,_,_,_=f.fixture()
        pointer=dict(endpoint_id=row["endpoint_id"],evaluation_root_id=row["evaluation_root_id"],
            physical_root_sha256=row["physical_root_sha256"],original_status=row["status"],
            controls=row["controls"],states=row["controls"]+1,file="CPU_FIXTURE.json")
        a.verify_pointer(pointer,row)
        for key,value in dict(original_status="SUCCESS",controls=999,states=1000,physical_root_sha256="0"*64).items():
            changed=dict(pointer,**{key:value})
            with self.subTest(field=key),self.assertRaises(ValueError):a.verify_pointer(changed,row)

    def test_independent_metrics_and_corrupted_outputs(self):
        row,records,mapping,trace=f.fixture()
        members={}
        for label,values in (("PHYSICS",records),("TRACE",trace)):
            raw=b"".join((json.dumps(v)+"\n").encode() for v in values)
            compressed=gzip.compress(raw);name=label+".jsonl.gz";members[name]=compressed
            if label=="PHYSICS":row["observer"]=dict(file=name,compressed=a.audit.proof(compressed),raw_bytes=len(raw),raw_sha256=a.audit.proof(raw)["sha256"])
            else:row.update(trace_file=name,compressed_trace=a.audit.proof(compressed),trace_bytes=len(raw),trace_sha256=a.audit.proof(raw)["sha256"])
        summary=f.w.episode_summary(row,records,mapping,trace)
        checked=a.verify_episode(summary,row,members,mapping)
        self.assertEqual(checked["controls"],3)
        for change in ("metric","timeline","columns","status"):
            result=copy.deepcopy(summary)
            if change=="metric":result["block_planar_motion"]["sampled_path_mm"]+=1
            if change=="timeline":result["timeline"][0][1]+=.01
            if change=="columns":result["timeline_columns"][1]="wrong unit"
            if change=="status":result["original_status"]="SUCCESS"
            with self.subTest(change=change),self.assertRaises(ValueError):a.verify_episode(result,row,members,mapping)


if __name__=="__main__":unittest.main()
