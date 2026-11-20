"""A user pause delivers STOP but never turns into an automatic RESUME."""
from contextlib import nullcontext, redirect_stdout
import importlib
from io import StringIO
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'research/ab_a_next'))
operator=importlib.import_module('operate_native_live')


class NativeOperatorPauseTests(unittest.TestCase):
    def test_user_pause_still_delivers_stop_to_the_armed_native_worker(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.ops/local') as directory:
            spec=dict(run_id='operator-fixture',trial='a'*32)
            observed=dict(status='RUNNING',version=9,proof=operator.request_value(spec,'ARMED',committed=6))
            messages=[]
            def mailbox(drive,bound,role,value=None):
                if value is not None:messages.append(value);return value
                return operator.request_value(spec,'WAIT')
            with patch.object(operator.audit,'FOLDER',Path(directory)), \
                    patch.object(operator,'inspect',return_value=observed), \
                    patch.object(operator,'binding',return_value=(spec,None,None)), \
                    patch.object(operator,'drive_session',return_value=object()), \
                    patch.object(operator,'mailbox',side_effect=mailbox), \
                    patch.object(operator.audit,'guard',side_effect=RuntimeError('A scoped STOP applies')):
                result=operator.advance(None)
            self.assertEqual(result['command_sent'],'STOP')
            self.assertEqual(messages,[operator.request_value(spec,'STOP')])
            self.assertTrue((Path(directory)/'STOP_INTENT.json').exists())

    def test_user_pause_leaves_native_checkpoint_without_sending_resume(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.ops/local') as directory:
            spec=dict(run_id='operator-fixture',trial='a'*32)
            observed=dict(status='RUNNING',version=9,proof=operator.request_value(spec,'PAUSED',
                committed=6,checkpoint_sha256='b'*64))
            with patch.object(operator.audit,'FOLDER',Path(directory)), \
                    patch.object(operator,'inspect',return_value=observed), \
                    patch.object(operator,'binding',return_value=(spec,None,None)), \
                    patch.object(operator,'drive_session',return_value=object()), \
                    patch.object(operator,'mailbox',return_value=operator.request_value(spec,'STOP')) as mailbox, \
                    patch.object(operator.audit,'guard',side_effect=RuntimeError('A scoped STOP applies')):
                result=operator.advance(None)
            self.assertEqual(result['status'],'USER_PAUSED_AT_NATIVE_CHECKPOINT')
            self.assertEqual(mailbox.call_count,1)
            self.assertFalse((Path(directory)/'RESUME_INTENT.json').exists())


class NativeOperatorQueueTests(unittest.TestCase):
    def test_same_saved_run_is_observed_after_an_hour_in_queue(self):
        seconds = 0
        observations = []
        def clock():
            return seconds
        def sleep(delay):
            nonlocal seconds
            seconds += delay
        def advance(_api):
            if seconds<6:
                observations.append('AWAITING_EDITOR_SAVE')
                return dict(status='AWAITING_EDITOR_SAVE', version=12)
            if seconds < 3600:
                return dict(status='QUEUED', version=13)
            if seconds < 3606:
                observations.append('ARMED')
                return dict(status='RUNNING', version=13, proof={'command':'ARMED'}, command_sent='STOP')
            if seconds < 3612:
                observations.append('PAUSED')
                return dict(status='RUNNING', version=13, proof={'command':'PAUSED'}, command_sent='RESUME')
            return dict(status='COMPLETE', version=13)
        accepted = dict(status='NATIVE_LIVE_CONTROL_QUALIFICATION_ACCEPTED')
        with patch.object(operator.audit, 'writer', side_effect=nullcontext), \
                patch.object(operator, 'advance', side_effect=advance), \
                patch.object(operator, 'collect', return_value=accepted) as collect, \
                redirect_stdout(StringIO()):
            self.assertEqual(operator.watch(None, wait_for_editor=True, clock=clock, sleep=sleep), accepted)
        self.assertEqual(observations,['AWAITING_EDITOR_SAVE','ARMED','PAUSED'])
        collect.assert_called_once_with(None)


if __name__=='__main__':unittest.main()
