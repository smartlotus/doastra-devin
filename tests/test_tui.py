import unittest,tempfile,io
from pathlib import Path
from unittest.mock import Mock,patch
from spatial.core import write_json,read_json,default_config
from spatial.control import Controller,SnapshotReader,child_command
from spatial.tui import render_text,display_width,clip
from spatial.runtime import is_observer_command

class TUITests(unittest.TestCase):
    def setUp(self):
        # The stand-in project root has to sit inside the real project: spatial.control_worker's
        # status write resolves containment against the import-time project root, so a directory
        # under the OS default temp makes test_worker_records_pause_exit error with
        # "Output escapes project" instead of testing the worker. Same convention as test_n3.py.
        self.temp=tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]/'.runtime')
        self.root=Path(self.temp.name)
        (self.root/"configs").mkdir()
        write_json(self.root/"configs/research.json",default_config(),root=self.root)
        self.spawn=Mock(return_value=Mock(pid=12345))
        self.controller=Controller(self.root,spawn=self.spawn,alive=lambda p:bool(p and p.get("pid")==12345),
                                   identity=lambda pid:{"pid":pid,"created":1.})
    def tearDown(self):self.temp.cleanup()
    def test_launch_and_duplicate_guard(self):
        op=self.controller.launch()
        req=read_json(op/"request.json")
        self.assertEqual(req["command"],"launch")
        self.assertIn("--confirm",child_command(req,self.root))
        self.assertEqual(self.spawn.call_count,1)
        with self.assertRaises(RuntimeError):self.controller.launch()
    def test_pause_request(self):
        self.controller.launch()
        self.controller.pause()
        self.assertTrue((self.root/"STOP").exists())
    def test_idle_pause_is_not_future_stop(self):
        with self.assertRaises(RuntimeError):self.controller.pause()
        self.assertFalse((self.root/"STOP").exists())
    def test_no_outside_resume(self):
        with self.assertRaises(ValueError):self.controller.resume(self.root/".."/"elsewhere")
    def test_no_smoke_resume(self):
        p=self.root/"runs/smoke_x";p.mkdir(parents=True)
        with self.assertRaises(ValueError):self.controller.resume(p)
    def test_render_width_and_keys(self):
        s=SnapshotReader(self.root,alive=lambda p:False).snapshot()
        text=render_text(s,width=95,height=36)
        self.assertIn("[F]",text)
        self.assertIn("[P]",text)
        self.assertIn("[R]",text)
        self.assertTrue(all(display_width(line)<=94 for line in text.splitlines()))
        self.assertLessEqual(len(text.splitlines()),35)
        self.assertLessEqual(display_width(clip("中文测试",5)),5)
    def test_observer_does_not_block_gpu(self):
        self.assertTrue(is_observer_command(["python","-B","-m","spatial","tui"]))
        self.assertTrue(is_observer_command(["python","-m","spatial.control_worker","--request","x"]))
        self.assertFalse(is_observer_command(["python","-m","spatial","launch","--run","tui_training"]))
    def test_status_data_read_only(self):
        p=self.root/"runs/campaign_x";p.mkdir(parents=True)
        write_json(p/"manifest.json",{"identity":{"config":default_config(),"scope":"campaign"}},root=self.root)
        write_json(p/"baseline/jobs.json",[{},{}],root=self.root)
        write_json(p/"baseline/episodes/a.json",{"success":True,"valid":True},root=self.root)
        before=set(self.root.rglob("*"))
        snap=SnapshotReader(self.root,alive=lambda p:False).snapshot(p)
        stage=next(r for r in snap["stages"] if r["id"]=="baseline")
        self.assertEqual(stage["done"],1)
        self.assertEqual(stage["success"],1)
        self.assertEqual(before,set(self.root.rglob("*")))


    def test_resume_and_config_drift(self):
        p=self.root/"runs/campaign_resume";p.mkdir(parents=True)
        cfg=default_config()
        write_json(p/"manifest.json",{"identity":{"config":cfg,"scope":"campaign","code":{}}},root=self.root)
        write_json(self.root/"STOP",{"pause":True},root=self.root)
        op=self.controller.resume(p)
        self.assertTrue(read_json(op/"request.json")["resume"])
        self.assertFalse((self.root/"STOP").exists())
        self.assertEqual(self.spawn.call_count,1)
    def test_resume_rejects_completed(self):
        p=self.root/"runs/campaign_done";p.mkdir(parents=True)
        write_json(p/"terminal.json",{"status":"COMPLETE"},root=self.root)
        with self.assertRaises(ValueError):self.controller.resume(p)
    def test_resume_rejects_changed_config(self):
        p=self.root/"runs/campaign_changed";p.mkdir(parents=True)
        cfg=default_config();cfg["max_steps"]=99
        write_json(p/"manifest.json",{"identity":{"config":cfg,"scope":"campaign","code":{}}},root=self.root)
        with self.assertRaises(ValueError):self.controller.resume(p)
    def test_spawn_failure_preserves_pause(self):
        stop=self.root/"STOP";stop.write_bytes(b"existing stop")
        self.spawn.side_effect=OSError("spawn denied")
        with self.assertRaises(OSError):self.controller.launch()
        self.assertEqual(stop.read_bytes(),b"existing stop")
    def test_small_terminal_keeps_controls(self):
        s=SnapshotReader(self.root,alive=lambda p:False).snapshot()
        text=render_text(s,width=80,height=24)
        self.assertIn("[F]",text);self.assertIn("[R]",text)
        self.assertLessEqual(len(text.splitlines()),23)

    def test_worker_records_pause_exit(self):
        from spatial.control_worker import supervise
        op=self.root/".runtime/control/operations/worker_test"
        req={"command":"launch","run":str(self.root/"runs/campaign_worker"),"config":str(self.root/"configs/research.json")}
        write_json(op/"request.json",req,root=self.root)
        child=Mock(pid=321);child.wait.return_value=3
        spawn=Mock(return_value=child)
        with patch("spatial.control_worker.ROOT",self.root):
            state=supervise(op/"request.json",popen=spawn)
        self.assertEqual(state["state"],"PAUSED")
        self.assertEqual(read_json(op/"status.json")["exit_code"],3)
        self.assertFalse(spawn.call_args.kwargs.get("shell",False))
    def test_direct_cli_lock_association(self):
        p=self.root/"runs/expert_collection_direct";p.mkdir(parents=True)
        write_json(self.root/".runtime/campaign.lock",{"pid":99,"created":1,"run":str(p)},root=self.root)
        snap=SnapshotReader(self.root,alive=lambda x:bool(x and x.get("pid")==99)).snapshot(p)
        self.assertTrue(snap["active"])

    def test_mutable_status_write_retries_brief_reader_lock(self):
        import threading,time
        from spatial.core import write_json,read_json
        p=self.root/"status.json";write_json(p,{"n":0},root=self.root)
        entered=threading.Event()
        def reader():
            with open(p,"rb"):
                entered.set();time.sleep(.08)
        thread=threading.Thread(target=reader);thread.start();entered.wait()
        try:
            write_json(p,{"n":1},root=self.root,overwrite=True)
        finally:thread.join()
        self.assertEqual(read_json(p),{"n":1})

    def test_expert_reservation_is_not_elapsed_time(self):
        p=self.root/"runs/expert_collection_clock";p.mkdir(parents=True)
        write_json(p/"elapsed.json",{"seconds":240,"reservation_for":"pending"},root=self.root)
        write_json(p/"heartbeat.json",{"seconds":3,"completed":0},root=self.root)
        snap=SnapshotReader(self.root,alive=lambda x:False).snapshot(p)
        self.assertEqual(snap["stages"][0]["seconds"],3)
    def test_default_selection_prefers_active_run(self):
        old=self.root/"runs/expert_collection_zz_old";old.mkdir(parents=True)
        write_json(old/"terminal.json",{"status":"COMPLETE"},root=self.root)
        op=self.controller.launch()
        expected=read_json(op/"request.json")["run"]
        snapshot=SnapshotReader(self.root,alive=self.controller.alive).snapshot()
        self.assertEqual(snapshot["run"],expected)
if __name__=="__main__":unittest.main()






