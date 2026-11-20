"""Identity-only extraction ignores outcome values and circular forbidden lists."""
import copy
import importlib
from pathlib import Path
import sys
import unittest

TASK=Path(__file__).resolve().parents[2];sys.path.insert(0,str(TASK/'research/ab_a_next'))
m=importlib.import_module('historical_origin_audit')


class OriginTests(unittest.TestCase):
    def test_outcome_change_or_reordering_does_not_select_which_identity_is_kept(self):
        value={'rows':[{'reset_seed':1,'initial_state_sha256':'a'*64,'success':True,'loss':0.},
            {'reset_seed':2,'initial_state_sha256':'b'*64,'success':False,'loss':100.}]}
        left=m.identities(value);changed=copy.deepcopy(value)
        for row in changed['rows']:row['success']=not row['success'];row['loss']=-999
        self.assertEqual(m.identities(changed),left)
        changed['rows'].reverse();right=m.identities(changed)
        self.assertEqual({r['sha256'] for r in left},{r['sha256'] for r in right})
        self.assertFalse(any('success' in r['identity'] or 'loss' in r['identity'] for r in left))
    def test_circular_forbidden_lists_are_not_identity_origins(self):
        value={'forbidden_reset_sha256':['a'*64], 'forbidden_nested':{'initial_state_sha256':'b'*64},
            'physical_roots':{'root1':'c'*64}}
        rows=m.identities(value);self.assertEqual([r['sha256'] for r in rows],['c'*64])
    def test_only_exact_finite_digest_identity_fields_are_kept(self):
        value={'initial_state_sha256':'wrong','checkpoint_sha256':'a'*64,'physical_root_sha256':'b'*64,
            'state_id':'ancestor17','reset_seed':12,'model':'never retain','timeout':True}
        row,=m.identities(value)
        self.assertEqual(row['sha256'],'b'*64);self.assertEqual(row['identity'],{'state_id':'ancestor17','reset_seed':12})


if __name__=='__main__':unittest.main()
