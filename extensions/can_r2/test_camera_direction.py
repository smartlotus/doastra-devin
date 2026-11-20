from pathlib import Path
import sys
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from extensions.can_r2.camera_direction import compare_landmarks,project


class CameraDirectionTests(unittest.TestCase):
    def test_native_opengl_camera_projection(self):
        self.assertTrue(np.array_equal(project([0,0,-1],np.zeros(3),np.eye(3),90),[42,42]))
        self.assertGreater(project([.5,.5,-1],np.zeros(3),np.eye(3),90)[0],42)
        self.assertGreater(project([.5,.5,-1],np.zeros(3),np.eye(3),90)[1],42)
        with self.assertRaises(ValueError):project([0,0,1],np.zeros(3),np.eye(3),90)

    def test_detects_flipped_image_and_missing_landmarks(self):
        rows=[dict(name='a',predicted=[10,10],measured=[11,12]),dict(name='b',predicted=[50,60],measured=[51,62])]
        self.assertEqual(len(compare_landmarks(rows)),2)
        flipped=[dict(**{k:v for k,v in x.items() if k!='measured'},measured=[x['measured'][0],84-x['measured'][1]]) for x in rows]
        with self.assertRaisesRegex(ValueError,'direction differs'):compare_landmarks(flipped)
        with self.assertRaisesRegex(ValueError,'insufficient'):compare_landmarks(rows[:1])


if __name__=='__main__':unittest.main(verbosity=2)
