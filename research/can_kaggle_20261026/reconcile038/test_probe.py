import unittest
from types import SimpleNamespace as S
from .probe import REF, probe


class Api:
    def __init__(self, pages):
        self.pages = iter(pages)
    def dataset_list_with_response(self, **kwargs):
        assert kwargs['mine'] is True
        return next(self.pages)


class Tests(unittest.TestCase):
    def test_absence_and_403_stay_unknown(self):
        def denied(api):
            error = RuntimeError('sensitive signed URL')
            error.response = S(status_code=403)
            raise error
        result = probe(Api([S(datasets=[], next_page_token=None)]), {}, denied)
        self.assertEqual(result['status'], 'UNKNOWN_RECONCILE_NO_REPLAY')
        self.assertEqual(result['metadata_or_index_failure']['http_status'], 403)
        self.assertNotIn('sensitive', str(result))

    def test_exact_private_index_is_not_bytes_or_launch(self):
        result = probe(Api([S(datasets=[], next_page_token=None)]), {'a': 4},
            lambda api: dict(id=9, ref=REF, is_private=True, current_version_number=1),
            lambda api, ref: {'a': 4} if ref == REF+'/1' else None)
        self.assertEqual(result['status'], 'PRIVATE_VERSION1_INDEX_MATCHES_BYTES_UNVERIFIED')
        self.assertFalse(result['kernel_admitted'])
        self.assertFalse(result['byte_readback'])

    def test_repeated_cursor_is_incomplete(self):
        page = S(datasets=[], next_page_token='repeat')
        result = probe(Api([page, page]), {}, lambda api: {})
        self.assertFalse(result['own_inventory']['complete'])
        self.assertEqual(result['status'], 'UNKNOWN_RECONCILE_NO_REPLAY')

    def test_wrong_ref_cannot_confirm_original(self):
        result = probe(Api([S(datasets=[], next_page_token=None)]), {},
            lambda api: dict(id=9, ref='other/slug'))
        self.assertEqual(result['status'], 'UNKNOWN_RECONCILE_NO_REPLAY')

    def test_index_failure_does_not_erase_existence(self):
        def denied(api, ref):
            raise OSError('index unavailable')
        result = probe(Api([S(datasets=[], next_page_token=None)]), {},
            lambda api: dict(id=9, ref=REF, is_private=True, current_version_number=1), denied)
        self.assertEqual(result['status'], 'ORIGINAL_OBJECT_EXISTS_BYTES_UNVERIFIED')


if __name__ == '__main__':
    unittest.main()
