import json
from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from guard import (RUNTIME, apply_exclusions, atomic_json, exclusion_plan, load_state,
                   parse_device_status, rollback_exclusions)
from policy import Policy, State, decide


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.obs = dict(network_ok=True, service='Stopped', ipc_ok=False,
                        active_sessions=0, session_query_ok=True, identity_ok=True,
                        server_present=False)
        self.state = State(bad_since=0)

    def decision(self, **changes):
        return decide({**self.obs, **changes}, self.state, 200, Policy(), True)

    def test_stopped_service_confirmed_then_started(self):
        self.assertEqual(decide(self.obs, State(), 100, Policy(), True), 'CONFIRMING_FAILURE')
        self.assertEqual(self.decision(), 'START_SERVICE')

    def test_active_session_prevents_recovery(self):
        self.assertEqual(self.decision(active_sessions=1), 'ACTIVE_SESSION')
        self.assertIsNone(self.state.bad_since)

    def test_network_failure_resets_failure_window(self):
        self.assertEqual(self.decision(network_ok=False), 'NETWORK_UNAVAILABLE')
        self.assertIsNone(self.state.bad_since)

    def test_ui_hang_does_not_restart_live_host(self):
        self.assertEqual(self.decision(service='Running', server_present=True), 'IPC_FAILED_HOST_STATE_UNKNOWN')

    def test_unknown_sessions_fail_closed(self):
        self.assertEqual(self.decision(service='Running', active_sessions=None, session_query_ok=False), 'HOST_STATE_UNKNOWN')

    def test_transition_identity_and_permission(self):
        self.assertEqual(self.decision(service='StartPending'), 'SERVICE_STATE_UNKNOWN_OR_TRANSITIONING')
        self.assertEqual(self.decision(identity_ok=False), 'IDENTITY_UNVERIFIED')
        self.assertEqual(decide(self.obs, self.state, 200, Policy(), False), 'RECOVERY_DISABLED')

    def test_rate_limits_and_cooldown(self):
        self.state.attempts = [100]
        self.assertEqual(self.decision(), 'COOLDOWN')
        self.state.attempts = [10, 100]
        self.assertEqual(self.decision(), 'HOURLY_CIRCUIT_OPEN')
        self.state.attempts = [10, 20, 30, 40, 100]
        self.assertEqual(self.decision(), 'DAILY_CIRCUIT_OPEN')

    def test_clock_reversal_does_not_trigger_recovery(self):
        self.state.bad_since = 300
        self.assertEqual(self.decision(), 'CONFIRMING_FAILURE')

    def test_sleep_or_observation_gap_requires_new_failure_window(self):
        self.state.last_seen = 50
        self.assertEqual(self.decision(), 'CONFIRMING_FAILURE')
        self.assertEqual(self.state.bad_since, 200)

    def test_attempt_limits_survive_worker_restart(self):
        RUNTIME.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=RUNTIME) as directory:
            path = Path(directory)
            atomic_json(path / 'recovery-state.json', {'bad_since': 0, 'attempts': [10, 100]})
            with patch('guard.RUNTIME', path):
                restored = load_state()
            self.assertEqual(decide(self.obs, restored, 200, Policy(), True), 'HOURLY_CIRCUIT_OPEN')

    def test_plain_text_empty_device_status_is_a_confirmed_zero(self):
        self.assertEqual(parse_device_status('No active device connections'),
                         {'session_query_ok': True, 'active_sessions': 0})

    def test_json_device_status_still_parses(self):
        payload = json.dumps({'success': True, 'data': {'connected_devices': [{"id": "x"}]}})
        self.assertEqual(parse_device_status(payload),
                         {'session_query_ok': True, 'active_sessions': 1})


class ExclusionTests(unittest.TestCase):
    def test_idempotent_and_exact_rollback_preserves_other_apps(self):
        RUNTIME.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=RUNTIME) as directory:
            root = Path(directory)
            db = root / 'vpn.db'
            install = root / 'UU'
            (install / 'bin').mkdir(parents=True)
            (install / 'GameViewer.exe').touch()
            (install / 'bin/GameViewerServer.exe').touch()
            with closing(sqlite3.connect(db)) as c, c:
                c.execute('CREATE TABLE AppInfo(dbID INTEGER PRIMARY KEY AUTOINCREMENT, appName TEXT NOT NULL, id TEXT NOT NULL, iconBytes BLOB)')
                c.execute('INSERT INTO AppInfo(appName,id) VALUES(?,?)', ('QQ', 'QQ.exe'))
                c.execute('INSERT INTO AppInfo(appName,id) VALUES(?,?)', ('existing UU', str((install / 'GameViewer.exe').resolve())))
            self.assertEqual(len(exclusion_plan(db, install)['missing']), 1)
            result = apply_exclusions(db, install, root / 'state')
            self.assertEqual(result['inserted'], 1)
            self.assertEqual(apply_exclusions(db, install, root / 'state')['inserted'], 0)
            receipt = json.loads(Path(result['receipt']).read_text())
            self.assertEqual(receipt['phase'], 'committed')
            self.assertEqual(rollback_exclusions(result['receipt'], db)['removed'], 1)
            self.assertEqual(rollback_exclusions(result['receipt'], db)['removed'], 0)
            with closing(sqlite3.connect(db)) as c:
                self.assertEqual(c.execute('SELECT appName FROM AppInfo ORDER BY dbID').fetchall(), [('QQ',), ('existing UU',)])

    def test_missing_database_does_not_create_empty_database(self):
        RUNTIME.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=RUNTIME) as directory:
            db = Path(directory) / 'missing.db'
            with self.assertRaises(sqlite3.OperationalError):
                exclusion_plan(db)
            self.assertFalse(db.exists())


if __name__ == '__main__':
    unittest.main()
