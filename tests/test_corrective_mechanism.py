import importlib.util
from pathlib import Path
import numpy as np
import pytest

spec=importlib.util.spec_from_file_location('c012_analysis',Path(__file__).resolve().parents[1]/'reports/corrective_mechanism_20261016/analyze.py')
d=importlib.util.module_from_spec(spec);spec.loader.exec_module(d)

def test_original_component_taxonomy_does_not_invent_contact_truth():
    a=d.taxonomy(np.array([.04,.02]),np.array([20.,10.]),False);assert a['failure_class']=='NEITHER_COMPONENT_THRESHOLD_REACHED'
    b=d.taxonomy(np.array([.01,.03]),np.array([20.,3.]),False);assert b['failure_class']=='COMPONENT_THRESHOLDS_NOT_SIMULTANEOUS'
    c=d.taxonomy(np.array([.04,.01]),np.array([20.,3.]),True);assert c['first_joint_step']==73

def test_physical_action_discrepancy_has_correct_units_and_first_lane():
    teacher=np.zeros((8,2),np.float32);student=teacher.copy();student[1,0]=.001
    r=d.action_discrepancy(student,teacher)
    assert r['first_exact_action_difference_step']==73
    assert abs(r['first_H6_lane_l2_mm'][1]-1)<1e-6 and abs(r['first_H6_rms_l2_mm']-1/np.sqrt(6))<1e-6

def test_stored_window_mismatch_is_evidence_fault():
    a=dict(cam_top=np.zeros((2,2,2,3),np.uint8),cam_side=np.zeros((2,2,2,3),np.uint8),joint_state=np.zeros((2,5),np.float32));b={n:v.copy() for n,v in a.items()};b['cam_top'][1,0,0,0]=1
    with pytest.raises(d.EvidenceFault,match='cam_top'):d.same_window(a,b,'fixture')
