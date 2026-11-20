import copy
import pytest
from research.fte_followup.cycle import choose_branch, Cycle
from research.skill_recovery import common


def result(successes, old=2):
    return {'summary': {'fte6': {'valid':20,'successes':successes},
                        'old_bc': {'valid':20,'successes':old}},
            'rows': {'fte6': [{'success':True}, {'success':False,'reached_near':True}]}}


def test_complete_data_and_registered_branch_priority():
    assert choose_branch(result(10)) == 'SECOND_SEED'
    assert choose_branch(result(9)) == 'STUDENT_STATE_CORRECTION'
    absent = result(0)
    absent['rows']['fte6'] = [{'success':False,'ee_block_contact':True}]
    assert choose_branch(absent) == 'CLOSE_NO_SUPPORTED_EXTENSION'
    partial = result(10)
    partial['summary']['fte6']['valid'] = 19
    with pytest.raises(ValueError,match='all 20'):
        choose_branch(partial)


def test_finished_followup_stage_is_bound_to_its_receipt(tmp_path):
    cycle = Cycle(tmp_path/'cycle','test')
    receipt = tmp_path/'result.json'
    common.write_json(receipt,{'status':'COMPLETE'})
    cycle.state['stages']['measured'] = {'status':'COMPLETE',
        'receipt_sha256':common.sha256_file(receipt)}
    assert cycle.stage('measured','irrelevant',[],tmp_path,receipt)
    common.write_json(receipt,{'status':'modified'})
    with pytest.raises(ValueError,match='receipt drift'):
        cycle.stage('measured','irrelevant',[],tmp_path,receipt)
