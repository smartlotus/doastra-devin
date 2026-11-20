import unittest,tempfile
from pathlib import Path
import numpy as np
from spatial.student_data import select_ids,SampleStream,learning_conditions
from spatial.student_train import train_spec,validate_train_spec

class StudentTests(unittest.TestCase):
    def pool(self):
        return [{"id":f"{cell}_{i}","cell":cell,"split":"train","frames":30}
                for cell,n in [("home",24),("target_x_m020",4),("target_x_p020",4),("target_y_m020",4),("target_y_p020",4)]
                for i in range(n)]
    def test_equal_budget(self):
        rows=self.pool()
        for group in ("current_support","random","stratified"):
            chosen=select_ids(rows,group,20,901)
            self.assertEqual(len(chosen),20);self.assertEqual(len(set(chosen)),20)
        chosen=select_ids(rows,"stratified",20,901)
        self.assertEqual(sum(x.startswith("home_") for x in chosen),4)
    def test_split_leak_rejected(self):
        rows=self.pool();rows[0]["split"]="test"
        with self.assertRaises(ValueError):select_ids(rows,"random",20,1)
    def test_stream_roundtrip(self):
        stream=SampleStream([20,40],101)
        stream.draw(7);state=stream.state()
        expected=stream.draw(9)
        restored=SampleStream([20,40],999);restored.restore(state)
        self.assertEqual(expected,restored.draw(9))
    def test_conditions(self):
        c=learning_conditions()
        self.assertEqual(len(c),13)
        self.assertEqual(len({r["id"] for r in c}),13)
    def test_config_contract(self):
        c=train_spec();validate_train_spec(c)
        c["updates"]=0
        with self.assertRaises(ValueError):validate_train_spec(c)

    def test_student_control_command(self):
        from spatial.control import child_command
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            request={"command":"student-launch","run":str(root/"runs/student_campaign_x"),"config":str(root/"configs/student.json")}
            command=child_command(request,root)
            self.assertIn("RELAUNCH",command)
            self.assertNotIn("LAUNCH",command)
    def test_stage_plan_counts(self):
        from spatial.student_suite import suite_spec,plan
        c=suite_spec()
        full=plan(c,"full")
        self.assertEqual(sum(n["kind"]=="train" for n in full),10)
        self.assertEqual(next(n for n in full if n["id"]=="local_confirmation")["expected"],900)
        self.assertEqual(next(n for n in full if n["id"]=="oracle")["expected"],60)
        self.assertEqual(len([n for n in full if n["id"].startswith("eval_")]),9)

    def test_student_tui_snapshot(self):
        from spatial.control import SnapshotReader
        from spatial.tui import render_text
        from spatial.student_suite import suite_spec,plan
        from spatial.core import write_json
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);run=root/"runs/student_pilot_test";run.mkdir(parents=True)
            write_json(run/"manifest.json",{"identity":{"scope":"student","config":suite_spec()},"stage_plan":plan(suite_spec(),"pilot")},root=root)
            write_json(run/"pilot_train/heartbeat.json",{"updates":123,"total_updates":1000,"loss":.5,"elapsed":22},root=root)
            snapshot=SnapshotReader(root,alive=lambda x:False).snapshot(run)
            self.assertTrue(snapshot["units_mixed"])
            row=next(x for x in snapshot["stages"] if x["id"]=="pilot_train")
            self.assertEqual(row["done"],123)
            self.assertIn("0.5000",row["metric"])
            self.assertIn("[B]",render_text(snapshot,width=80,height=24))
if __name__=="__main__":unittest.main()



