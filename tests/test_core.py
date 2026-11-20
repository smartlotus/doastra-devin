import unittest, tempfile, math
from pathlib import Path
from spatial.core import inside, write_json, read_json, digest, conditions, variants, wilson, paired, stable_key
from spatial.selection import select_demonstrations

class CoreTests(unittest.TestCase):
    def test_containment_and_symlink(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)/"root"; root.mkdir()
            self.assertEqual(inside(root, root/"child"), root/"child")
            with self.assertRaises(ValueError): inside(root, root/".."/"outside")
            with self.assertRaises(ValueError): inside(root, Path(t))
    def test_write_once(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/"x.json"
            write_json(p, {"a":1}, root=Path(t))
            self.assertEqual(read_json(p), {"a":1})
            with self.assertRaises(FileExistsError): write_json(p, {"a":2}, root=Path(t))
    def test_conditions(self):
        rows=conditions()
        self.assertEqual(len(rows),38)
        self.assertEqual(len({r["id"] for r in rows}),38)
        self.assertEqual(sum(r["kind"]=="object" for r in rows),12)
        self.assertEqual(len(variants()),4)
        self.assertEqual(variants()["act_step1"]["te"],None)
        self.assertEqual(variants()["act_a2"]["te"],.01)
    def test_statistics(self):
        self.assertEqual(wilson(0,0), (None,None))
        self.assertLess(wilson(0,20)[1], .17)
        self.assertGreater(wilson(20,20)[0], .83)
        self.assertAlmostEqual(paired(15,10),.42435622215270996)
    def test_identity(self):
        self.assertEqual(digest({"a":1,"b":2}),digest({"b":2,"a":1}))
        self.assertNotEqual(stable_key("x",1), stable_key("x",2))
        self.assertNotIn("|",stable_key("x",1))
    def test_selection_disjoint_and_equal(self):
        pool=[{"id":str(i),"cell":str(i%4),"split":"train","support":True} for i in range(20)]
        scores={str(i): .2*i for i in range(4)}
        for method in ["current_support","random","uniform","boundary"]:
            chosen=select_demonstrations(pool,method,8,42,scores)
            self.assertEqual(len(chosen),8)
            self.assertEqual(len({x["id"] for x in chosen}),8)
    def test_no_test_data_selection(self):
        with self.assertRaises(ValueError):
            select_demonstrations([{"id":"bad","cell":"x","split":"test"}],"random",1,42,{})

if __name__=="__main__": unittest.main()

