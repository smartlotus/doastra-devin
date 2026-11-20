import unittest
from .host import require_group_confirmation, accept,bootstrap_closed_without_compute,require_no_bootstrap_stop


class HostClosureTests(unittest.TestCase):
    def test_guard_stop_blocks_scientific_dispatch(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2]/'.runtime') as tmp:
            p=Path(tmp);require_no_bootstrap_stop(p);(p/'guard').mkdir()
            (p/'guard/GUARD_STOP_REQUEST.json').write_text('{}')
            with self.assertRaisesRegex(RuntimeError,'STOP'):require_no_bootstrap_stop(p)
    def test_bootstrap_closeout_refuses_unknown_or_dispatched_work(self):
        import tempfile,json
        from pathlib import Path
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2]/'.runtime') as tmp:
            p=Path(tmp);(p/'BINDING.json').write_text('{}')
            self.assertTrue(bootstrap_closed_without_compute(p))
            (p/'SOURCE_RESTORE_DISPATCH_INTENT.json').write_text('{}')
            self.assertFalse(bootstrap_closed_without_compute(p))
            (p/'SOURCE_RESTORE_EXIT.json').write_text(json.dumps(dict(child_closed=True)))
            self.assertTrue(bootstrap_closed_without_compute(p))
            (p/'COMPUTE_DISPATCH_INTENT.json').write_text('{}')
            self.assertFalse(bootstrap_closed_without_compute(p))
    def test_empty_kernel_response_does_not_authorize_release(self):
        with self.assertRaises(ValueError): require_group_confirmation([])

    def test_error_even_with_marker_refuses_release(self):
        with self.assertRaises(ValueError):
            require_group_confirmation([dict(text='B1_NEXT_ORIGINAL_GROUP_EMPTY'),dict(output_type='error')])

    def test_positive_original_group_marker(self):
        require_group_confirmation([dict(output_type='stream',text='B1_NEXT_ORIGINAL_GROUP_EMPTY\n')])
        self.assertEqual(accept.__module__,'research.b1_remaining_20261024.readback')
