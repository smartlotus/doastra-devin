from copy import deepcopy
import numpy as np
import pytest
from research.coupled_goal import config,runner
def test_selection_has_one_fixed_cut_and_no_new_reset():
 c=config.build();assert c['episodes']==1 and c['new_reset_states']==0 and c['cell']['cut_step']==870 and c['continuation_steps']==130
def test_seed_is_fixed_by_absolute_query_step():
 c=config.build();assert runner.seed_for(c['cell'],870)==runner.seed_for(c['cell'],870);assert runner.seed_for(c['cell'],876)!=runner.seed_for(c['cell'],870)
def test_reading_requires_complete_teacher_outcome():
 c=config.build();assert config.decide(c,{'success':True})['reading']=='coupled_reference_recovery_demonstrated';assert config.decide(c,{'success':False})['reading']=='bounded_coupled_recovery_not_demonstrated'
def test_bank_input_digest_is_ordered():
 a={'cam_top':np.zeros((2,2)), 'joint_state':np.ones((2,5))};b=deepcopy(a);assert runner.arrays_digest(a)==runner.arrays_digest(b);b['joint_state'][0,0]=2;assert runner.arrays_digest(a)!=runner.arrays_digest(b)
