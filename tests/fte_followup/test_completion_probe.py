import numpy as np
from research.fte_followup.completion_probe import grouped_metrics


def test_contact_grouping_retains_masked_lane_denominators():
    target=np.zeros((3,6,2))
    prediction=np.zeros_like(target)
    prediction[0]=.001
    prediction[1]=.003
    prediction[2]=.008
    mask=np.ones((3,6))
    mask[1,3:]=0
    grouped=grouped_metrics(prediction,target,mask,['contact','contact','lost'])
    assert grouped['contact']['windows']==2
    assert grouped['contact']['metrics']['masked_lanes']==9
    assert abs(grouped['contact']['metrics']['mae_coord_mm']-1.6667)<.0001
    assert grouped['lost']['metrics']['mae_coord_mm']==8
