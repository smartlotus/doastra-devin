import json
import unittest
from .secret_bootstrap import validate, SCOPES


class SecretValidation(unittest.TestCase):
    def payload(self):
        return dict(access_token='fixture-not-real', expires_at_epoch=5000,
                    scopes=sorted(SCOPES))

    def check_value(self, value, **kw):
        return validate(json.dumps(value), now=1000,
                        minimum_validity_seconds=kw.get('minimum', 3500))

    def test_original_short_schema(self):
        self.assertEqual(self.check_value(self.payload()), self.payload())

    def test_refuse_refresh_scope_and_lifetime(self):
        variants = []
        for key, val in [('refresh_token', 'fixture-secret'),
                         ('scopes', ['https://www.googleapis.com/auth/drive']),
                         ('expires_at_epoch', 2000), ('expires_at_epoch', float('nan')),
                         ('expires_at_epoch', True), ('access_token', 'token with spaces')]:
            v = self.payload(); v[key] = val; variants.append(v)
        for v in variants:
            with self.subTest(fields=list(v)):
                with self.assertRaises(ValueError) as error:
                    self.check_value(v)
                self.assertNotIn('fixture-secret', str(error.exception))
        with self.assertRaises(ValueError):
            self.check_value(self.payload(), minimum=60)

    def test_parser_error_does_not_disclose_input(self):
        with self.assertRaises(ValueError) as error:
            validate('sensitive-fixture', now=1000, minimum_validity_seconds=3500)
        self.assertNotIn('sensitive-fixture', str(error.exception))


if __name__ == '__main__':
    unittest.main()
