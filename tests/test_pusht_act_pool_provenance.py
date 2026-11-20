"""Synthetic metadata only:95 historical+1 new, no arrays/native/data admission."""
import json
from pathlib import Path
import tempfile
import unittest

from research.pusht_act_pool_20261021.portable_unit.dataset_adapter import validate_selection
from research.pusht_act_pool_20261021.portable_unit.manifest import digest, sha
from tests.test_pusht_act_pool_recipe import recipe


class Fixture:
    def __init__(self, root):
        self.root=Path(root);self.assets=[];self.poolid='c'*64
        sources=[]
        for source in ('a'*64,'b'*64):
            raw=self.put('gate-'+source[:1]+'.json',dict(status='SYNTHETIC_ORIGINAL_FIXTURE'))
            binding=dict(semantic_contract_sha256='d'*64,environment_sha256='e'*64,
                         production_assets_sha256='f'*64,observation_contract_sha256=source)
            q=self.put('qualification-'+source[:1]+'.json',dict(status='PASS',source_contract=source,
                        binding=binding,evidence_assets=[raw]))
            sources.append(dict(source_contract=source,qualification_asset=q,**binding))
        pool=self.put('pool.json',dict(schema='pusht.explicit-source-pool.v1',status='ACCEPTED',
            pool_contract_id=self.poolid,semantic_contract_sha256='d'*64,sources=sources))
        rows=[]
        for i in range(96):
            row=dict(id=str(i),root=i,condition='home' if i<48 else 'target_x_p030',
                     source='simulation_expert',source_contract='b'*64 if i==95 else 'a'*64,
                     split='train',label_qualified=True,steps=2,initial_fingerprint=f'{i:064x}')
            receipt=dict(pool_contract=self.poolid,row=dict(row,status='QUALIFIED'),
                raw_audit=dict(status='QUALIFIED_RAW_ADMISSION_PASS',root=i,
                    source_contract=row['source_contract'],initial_fingerprint=row['initial_fingerprint'],
                    label_qualified=True,raw_hashes_verified=True),original_archive=dict(sha256='1'*64))
            row['provenance_asset']=self.put(f'episodes/{i}/SOURCE_RECEIPT.json',receipt)
            rows.append(row)
        small=[str(i) for i in list(range(12))+list(range(48,60))]
        self.m=dict(line_id='mainline_pusht',experiment=recipe([7101,7102]),episodes=rows,
                    assets=self.assets,stats={},data=dict(small_episode_ids=small,
                    large_episode_ids=[str(i) for i in range(96)],normalization_fit_ids=small,
                    normalization_sha256=digest({}),pool_admission_asset=pool,pool_contract_id=self.poolid))

    def put(self, relative, value):
        p=self.root/relative;p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(json.dumps(value),encoding='utf8')
        self.assets.append(dict(relative_path=relative,size_bytes=p.stat().st_size,
                                sha256=sha(p),source_locator=str(p.resolve())))
        return relative

    def replace(self, relative, mutate, repin):
        p=self.root/relative;v=json.loads(p.read_text());mutate(v);p.write_text(json.dumps(v),encoding='utf8')
        if repin:
            a=next(a for a in self.assets if a['relative_path']==relative)
            a.update(size_bytes=p.stat().st_size,sha256=sha(p))


class ProvenanceTests(unittest.TestCase):
    def test_actual_metadata_adapter_accepts_explicit95plus1_without_renaming_sources(self):
        with tempfile.TemporaryDirectory() as d:
            f=Fixture(d);result=validate_selection(f.m,f.root)
            self.assertEqual(len(result),96)
            self.assertEqual({r['source_contract'] for r in result.values()},{'a'*64,'b'*64})
            self.assertEqual(len(validate_selection(f.m)),96)  # Pre-bundle absolute whitelist mode.

    def test_source_outside_pool_rejected_even_if_all_metadata_rehashed(self):
        with tempfile.TemporaryDirectory() as d:
            f=Fixture(d);f.m['episodes'][-1]['source_contract']='9'*64
            with self.assertRaisesRegex(ValueError,'outside explicit pool'):validate_selection(f.m,f.root)

    def test_source_rewrite_and_unknown_cannot_be_relabelled_by_export(self):
        for mutate in (lambda v:v['row'].update(source_contract='a'*64),
                       lambda v:v['row'].update(status='UNKNOWN'),
                       lambda v:v['raw_audit'].update(raw_hashes_verified=False)):
            with tempfile.TemporaryDirectory() as d:
                f=Fixture(d);f.replace('episodes/95/SOURCE_RECEIPT.json',mutate,True)
                with self.assertRaises(ValueError):validate_selection(f.m,f.root)

    def test_changed_receipt_bytes_rejected_before_its_claims_are_used(self):
        with tempfile.TemporaryDirectory() as d:
            f=Fixture(d);f.replace('episodes/95/SOURCE_RECEIPT.json',lambda v:v.update(pool_contract='2'*64),False)
            with self.assertRaisesRegex(ValueError,'Changed source evidence'):validate_selection(f.m,f.root)

    def test_readpoint_or_environment_mismatch_needs_explicit_qualification(self):
        with tempfile.TemporaryDirectory() as d:
            f=Fixture(d);f.replace('qualification-b.json',lambda v:v['binding'].update(environment_sha256='3'*64),True)
            with self.assertRaisesRegex(ValueError,'qualification binding'):validate_selection(f.m,f.root)

    def test_missing_receipt_whitelist_fails(self):
        with tempfile.TemporaryDirectory() as d:
            f=Fixture(d);f.m['assets']=[a for a in f.assets if a['relative_path']!='episodes/95/SOURCE_RECEIPT.json']
            with self.assertRaisesRegex(ValueError,'absent from asset whitelist'):validate_selection(f.m,f.root)


if __name__=='__main__':unittest.main()
