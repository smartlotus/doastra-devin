"""Exercise the actual renewal boundary before T1 snapshots a proxy session."""
import unittest
from types import SimpleNamespace
from research.b1_confirmed_bootstrap_20261024.host import tick_exchange
from research.pusht_host_repair_20261024.proxy_renew import RefreshingContents


class ProxyExchangeTests(unittest.TestCase):
    def test_expired_proxy_is_replaced_before_active_slot_confirmation(self):
        old = SimpleNamespace(token='old', endpoint='owned')
        new = SimpleNamespace(token='new', endpoint='owned')
        latest = {'session': old}
        def refresh():
            latest['session'] = new
            return dict(client=object(), expiry=10**12, endpoint='owned')
        client = RefreshingContents(object(), 0, 'owned', refresh, lambda value: None)
        exchange = SimpleNamespace(session=old)
        exchange.tick = lambda state: (exchange.session.token, state)
        self.assertEqual(tick_exchange(client, latest, exchange, {'boundary': 2}), ('new', {'boundary': 2}))
        self.assertEqual(client.generation, 1)

    def test_foreign_endpoint_does_not_reach_exchange(self):
        client = RefreshingContents(object(), 0, 'owned',
            lambda: dict(client=object(), expiry=10**12, endpoint='foreign'), lambda value: None)
        called = []
        exchange = SimpleNamespace(session='old', tick=lambda state: called.append(state))
        with self.assertRaises(ValueError):
            tick_exchange(client, {'session': 'foreign'}, exchange, {})
        self.assertEqual(called, [])
        self.assertEqual(exchange.session, 'old')


if __name__ == '__main__':
    unittest.main()
