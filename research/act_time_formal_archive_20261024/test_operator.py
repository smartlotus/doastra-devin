import tempfile
import unittest
from pathlib import Path
from .operator import snapshot, request_stop


class OperatorTests(unittest.TestCase):
    def test_verified_partial_pause_never_displays36_complete(self):
        import json
        with tempfile.TemporaryDirectory() as temp:
            run=Path(temp)
            (run/'RAW_ACCEPTANCE.json').write_text(json.dumps(dict(status='PAUSED_RAW_AUDITED',
                audit=dict(counts=dict(SUCCESS=0,FAILURE=1,INVALID_INITIAL=0,NOT_RUN=35)))))
            (run/'CONTROLLER_FINAL.json').write_text(json.dumps(dict(release=dict(status='RELEASE_CONFIRMED'))))
            (run/'PAUSE_ACCEPTANCE.json').write_text('{}')
            result=snapshot(run)
            self.assertEqual(result['confirmed_episodes'],1)
            self.assertEqual(result['status'],'PAUSED_DURABLE_AND_RELEASED_NOT_COMPLETE')

    def test_unstarted_observation_and_pause_do_not_create_run(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp) / 'run'
            self.assertEqual(snapshot(run)['status'], 'NOT_STARTED')
            with self.assertRaises(ValueError):
                request_stop(run)
            self.assertFalse(run.exists())

    def test_stop_only_targets_selected_live_run_and_preserves_terminal(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); live = root / 'live'; other = root / 'other'
            live.mkdir(); other.mkdir()
            self.assertEqual(request_stop(live)['status'], 'STOP_REQUESTED_NOT_CONFIRMED_PAUSED')
            self.assertTrue((live / 'STOP').exists())
            self.assertFalse((other / 'STOP').exists())
            (other / 'CONTROLLER_FINAL.json').write_text('{}')
            with self.assertRaises(ValueError):
                request_stop(other)
            self.assertFalse((other / 'STOP').exists())
