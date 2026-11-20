import unittest
from unittest.mock import Mock, MagicMock

from .release import cancel_exact_session, validate_session_id


class ReleaseTests(unittest.TestCase):
    def test_refuses_missing_or_non_integer_ids(self):
        for value in (None, 0, -1, "140696369", True):
            with self.assertRaises(ValueError):
                validate_session_id(value)

    def test_calls_only_exact_session(self):
        api = Mock(spec=["build_kaggle_client"])
        manager = MagicMock()
        api.build_kaggle_client.return_value = manager
        endpoint = manager.__enter__.return_value.kernels.kernels_api_client
        endpoint.cancel_kernel_session.return_value.to_dict.return_value = {}
        receipt = cancel_exact_session(api, 987654321)
        endpoint.cancel_kernel_session.assert_called_once()
        request = endpoint.cancel_kernel_session.call_args.args[0]
        self.assertEqual(request.kernel_session_id, 987654321)
        manager.__exit__.assert_called_once()
        self.assertEqual(receipt["kernel_session_id"], 987654321)
        self.assertFalse(receipt["kernel_deleted"])
        self.assertFalse(receipt["release_confirmed"])

    def test_rejects_known_notebook_id_before_contacting_provider(self):
        api = Mock(spec=["build_kaggle_client"])
        with self.assertRaises(ValueError):
            cancel_exact_session(api, 140696369, kernel_id=140696369)
        api.build_kaggle_client.assert_not_called()


if __name__ == "__main__":
    unittest.main()
