import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from scripts.maintenance import b1_archive_cache_policy_campaign as c


class CampaignTests(unittest.TestCase):
    def test_permanent_milestones_and_boundaries(self):
        for index in (0,1,10,11,21,22,32,33,43,-1,44,True):
            with self.assertRaises(ValueError): c.eligible(index,44)
        for index in (2,9,12,20,23,31,34,41):
            self.assertFalse(c.eligible(index,index+2))
            self.assertTrue(c.eligible(index,index+3))
        self.assertFalse(c.eligible(42,44))  # final successor remains conservatively protected

    def test_gate_refuses_current_before_reading_archives(self):
        with patch.object(c,'read',return_value={'next_index':14}),patch.object(c,'binding') as bind:
            with self.assertRaisesRegex(ValueError,'active successor'): c.gate({'index':12})
            bind.assert_not_called()

    def test_original_legacy_policy_is_reused(self):
        sentinel=object()
        with patch.object(c,'canonical_policy',return_value=sentinel):
            self.assertIs(c.policy(2),sentinel)
        from scripts.maintenance import b1_archive_cache_policy_late as late
        with patch.object(late,'policy',return_value=sentinel):
            self.assertIs(c.policy(9),sentinel)

    def layout(self):
        base=c.REPORT/'tests';base.mkdir(parents=True,exist_ok=True)
        root=Path(tempfile.mkdtemp(dir=base));campaign=root/'formal_batch001'
        rb=campaign/'unit013/predecessor_operation/readback';rb.mkdir(parents=True)
        data={'state.pt':b'tiny retained state','PACKET.json':b'{}','B1_PREDECESSOR_ACCEPTANCE.json':b'{"accepted":true}'}
        proof={'files':{k:{'bytes':len(v),'sha256':hashlib.sha256(v).hexdigest()} for k,v in data.items()}}
        (rb.parent/'READBACK.json').write_text(json.dumps(proof))
        for k,v in data.items(): (rb/k).write_bytes(v)
        for char in ('a','b'):
            d=rb/('download-'+char*32);d.mkdir()
            (d/'PACKET.json').write_bytes(data['PACKET.json'])
        os.link(rb/'state.pt',rb/('download-'+'a'*32)/'state.pt')
        patches=[patch.object(c,'ROOT',root),patch.object(c,'BASE',root),patch.object(c,'CAMPAIGN',campaign)]
        for p in patches:p.start();self.addCleanup(p.stop)
        return root,rb,data

    def test_retry_layout_all_aliases_and_evicted_name_survive(self):
        root,rb,data=self.layout()
        names=c.paths_for(12)
        self.assertEqual(len(names),4)
        target=rb/('download-'+'a'*32)/'state.pt';target.unlink()
        self.assertEqual(c.paths_for(12,names),names)
        self.assertEqual(len(c.paths_for(12)),3)

    def test_unknown_layout_and_metadata_refused(self):
        root,rb,data=self.layout()
        extra=rb/'other-checkpoint.pt';extra.write_bytes(b'x')
        with self.assertRaisesRegex(ValueError,'Unknown'):c.paths_for(12)
        extra.unlink();(rb/'PACKET.json').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'metadata differs'):c.paths_for(12)

    def test_physical_count_and_unlisted_link(self):
        root,rb,data=self.layout()
        original=rb/'state.pt';linked=rb/('download-'+'a'*32)/'state.pt'
        duplicate=root/'duplicate.pt';duplicate.write_bytes(data['state.pt'])
        expected=hashlib.sha256(data['state.pt']).hexdigest()
        groups=c.inode_groups([original,linked,duplicate],expected)
        self.assertEqual(sum(g['identity']['bytes'] for g in groups),2*len(data['state.pt']))
        os.link(duplicate,root/'unlisted.pt')
        with self.assertRaisesRegex(ValueError,'Unlisted'):c.inode_groups([original,linked,duplicate],expected)

    def test_default_cli_only_audits(self):
        with patch.object(c,'audit',return_value={}) as audit,patch.object(c,'policy') as policy,patch.object(c,'record_map') as record:
            c.main(['--unit','12']);audit.assert_called_once_with(12)
            policy.assert_not_called();record.assert_not_called()

    def test_explicit_evict_requires_original_consumer(self):
        p=object()
        with patch.object(c,'policy',return_value=p),patch.object(c,'offline_readback',return_value={}) as consumer:
            c.main(['--unit','12','evict'])
            self.assertIs(consumer.call_args.args[0],p)
            self.assertTrue(consumer.call_args.kwargs['release_cache'])


if __name__=='__main__':unittest.main()
