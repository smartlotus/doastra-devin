"""Reject version/source substitutions without importing cloud SDKs."""
from copy import deepcopy
from hashlib import sha256
import json
import unittest

import host_status_readback as reader


class StatusReadbackTests(unittest.TestCase):
    def inputs(self):
        notebook = json.dumps(dict(cells=[dict(cell_type="code", source=["pass\n"])])).encode()
        actual = dict(metadata=dict(ref=reader.REF, id=144951974, currentVersionNumber=1, isPrivate=True),
                      blob=dict(source=notebook.decode()))
        saved = dict(kernelId=144951974, versionNumber=1, ref="/code/"+reader.REF)
        prepared = dict(ref=reader.REF, notebook=dict(bytes=len(notebook), sha256=sha256(notebook).hexdigest()))
        return actual, {}, deepcopy(actual), saved, prepared, notebook

    def test_omitted_proto_enum_matches_installed_sdk_queue_default(self):
        self.assertEqual(reader.validate(*self.inputs())["provider_status"], "QUEUED")

    def test_explicit_terminal_status_and_private_source_binding(self):
        args = list(self.inputs())
        for status in (2, "COMPLETE"):
            args[1] = dict(status=status)
            self.assertEqual(reader.validate(*args)["provider_status"], "COMPLETE")

    def test_substituted_versions_source_and_ambiguous_response_are_rejected(self):
        mutations = [lambda a:a[0]["metadata"].update(id=144951975),
                     lambda a:a[2]["metadata"].update(currentVersionNumber=2),
                     lambda a:a[4]["notebook"].update(sha256="wrong"),
                     lambda a:a[1].update(status=99), lambda a:a[1].update(code=401)]
        for mutate in mutations:
            with self.subTest(mutation=mutate):
                args = list(self.inputs())
                mutate(args)
                with self.assertRaises(ValueError):
                    reader.validate(*args)


if __name__ == "__main__":
    unittest.main()
