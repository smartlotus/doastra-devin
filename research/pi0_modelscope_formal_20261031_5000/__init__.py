"""5000-update Pi0 revision: parameterized budget, v2 full-state checkpoints, wired resume.

This directory is a new revision, not an edit.  The frozen 250 modules
(``research/pi0_modelscope_formal_20261030`` and
``research/pi0_min_train_20261021/science_train_v1``) are imported read-only and are
never modified here; the engine byte hash is checked against the recorded
``SOURCE_MANIFEST.json`` value before any admission or plan is accepted.
"""

# Bytes measured from the repository working tree on 2026-10-31 (streamed SHA-256).
CONTRACT_5000_SHA = '658f93e9fbb1f23093cd4e2954c77f8b3fd25093705bff3bc47c2f6dedbcbfe8'
CONTRACT_5000_BYTES = 25012
DATA_BINDING_SHA = '7d9047a6bce38fbcfb19f1fa8530e7614b8b66e184696bca74d68d0bdb1a5f69'
DATA_BINDING_BYTES = 41324
# The file's real byte hash.  SOURCE_MANIFEST.self_reference.sha256 is a canonical
# hash with self_reference set to {}, not this file's hash; both are recorded and checked.
SOURCE_MANIFEST_SHA = '0ad6dcd46122e769813138347dd2752e5a2904ec49d6f898ee9104474f3f3204'
SOURCE_MANIFEST_CANONICAL_SHA = '6c031a6fe6992358cf23b61bd01eccf9bd7a0e98f5b1458fedf79234cac2539e'
SOURCE_MANIFEST_BYTES = 15820

CONTRACT_250_SHA = '822d0732d1b0a94cd4351cc9e8ec3119df6f1e9908ea5bfded6782d9997eb648'
CONTRACT_250_BYTES = 17083

# The frozen training kernel whose bytes must not move.
ENGINE_SHA = 'd83225afecffd778d87b2223ad65f697330ed15e1840ccb4a38be97814b82e3e'
ENGINE_BYTES = 5045

SCHEMA_V2 = 'pi0.common96.fullstate.v2'
SCHEMA_PLAN = 'pi0.modelscope.5000.plan.v1'
SCHEMA_BINDING = 'pi0.modelscope.formal.binding.v3'
SCHEMA_PREFLIGHT = 'pi0.modelscope.5000.preflight.v1'

UPDATES_5000 = 5000
SCHEDULE_5000 = (0, 250, 500, 1000, 2000, 3000, 4000, 5000)
LABELS_5000 = ('step0000', 'step0250', 'step0500', 'step1000',
               'step2000', 'step3000', 'step4000', 'step5000')
SCHEDULE_250 = (0, 125, 250)
LABELS_250 = ('step000', 'step125', 'step250')

DISK_MINIMUM_FREE_BYTES = 46000000000
CLOSEOUT_RESERVE_SECONDS = 1200
