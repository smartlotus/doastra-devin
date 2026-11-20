from copy import deepcopy
import numpy as np
import pytest
from research.renderer_context import config,runner

def bank():
    image=np.arange(768,dtype=np.uint8).reshape(16,16,3);raw=np.arange(32,dtype=np.float32).reshape(16,2)
    return {name:{'cam_top':np.stack([image,image]),'cam_side':np.stack([image,image]),'joint_state':np.zeros((2,5)), 'raw16':raw.copy()}
        for name in ('cold_minimal','cold_extra','warm_minimal','warm_extra')}

def test_factorial_contrasts_isolate_history_and_extra_renderer():
    b=bank();b['warm_minimal']['cam_top'][0,0,0,0]+=1;b['warm_extra']['cam_top'][0,0,0,0]+=1
    b['warm_minimal']['raw16'][1,0]+=1;b['warm_extra']['raw16'][1,0]+=1
    effects=runner.contrasts(b)
    assert not effects['extra_at_cold']['pixels_changed'] and not effects['extra_at_warm']['pixels_changed']
    assert effects['history_at_minimal']['pixels_changed'] and effects['history_at_extra']['served_changed']

def test_reading_retains_raw_tail_and_served_action_distinction():
    rules=['context_input_output_signal','context_pixels_only','context_output_without_pixels','context_not_reproduced'];cfg={'reading_rules':{s:s for s in rules}}
    b=bank();effects=runner.contrasts(b)
    assert config.decide(cfg,effects)['reading']=='context_not_reproduced'
    b['cold_extra']['raw16'][12,0]+=1;effects=runner.contrasts(b)
    assert config.decide(cfg,effects)['reading']=='context_output_without_pixels'
    assert not effects['extra_at_cold']['served_changed']
    b['cold_extra']['cam_side'][0,0,0,0]+=1
    assert config.decide(cfg,runner.contrasts(b))['reading']=='context_input_output_signal'

def test_incomplete_factorial_and_joint_mismatch_are_not_scientific_results():
    b=bank();b['warm_extra']['joint_state'][0,0]=1
    with pytest.raises(ValueError):runner.contrasts(b)
    with pytest.raises(ValueError):config.decide({'reading_rules':{}},{})
