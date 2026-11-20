from pathlib import Path
import tempfile,unittest
from .job_launcher import group_members

ROOT=Path(__file__).resolve().parents[2]


class GroupTests(unittest.TestCase):
    def test_parent_exit_does_not_hide_live_grandchild(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.runtime') as directory:
            proc=Path(directory)
            for pid,state,group in [(10,'Z',10),(11,'S',10),(12,'R',20)]:
                folder=proc/str(pid);folder.mkdir()
                fields=[state,'1',str(group)]+['0']*16+['1234']
                (folder/'stat').write_text(str(pid)+' (name with ) parens) '+' '.join(fields))
            self.assertEqual(group_members(10,proc),[dict(pid=11,start_ticks=1234,state='S')])
            (proc/'11/stat').unlink()
            self.assertEqual(group_members(10,proc),[])


if __name__=='__main__':unittest.main()
