"""Finite synthetic byte-pinned metadata; no history discovery or provider."""
import csv
import importlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
import hashlib


sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'research/ab_a_next'))
c=importlib.import_module('root_exclusion_collector')


def fixtures(root):
    sources=[]
    def put(rel,value,selectors=(),fields=()):
        path=root/rel;path.parent.mkdir(parents=True,exist_ok=True)
        body=value.encode() if isinstance(value,str) else json.dumps(value).encode();path.write_bytes(body)
        row=dict(path=rel,bytes=len(body),sha256=hashlib.sha256(body).hexdigest(),
                 field_selectors=list(selectors),identity_fields=[dict(selector=x) for x in fields])
        sources.append(row);return row
    put('frozen/FREEZE.json',dict(spec=dict(roots=[dict(root_id='old-a',reset_seed=10,condition='home')],
        policy_seed=999,max_probe=100,other=dict(count=12))),['$.roots','$.policy_seed','$.max_probe','$.unsupported..query'])
    put('pool/RESETS_MATERIALIZED.json',dict(resets=[dict(seed=11,initial_state_sha256='a'*64)]),fields=['$.resets[*].seed'])
    put('exposure.json',dict(registry=dict(physical_hashes=[
        dict(namespace='RESET_NPZ',sha256=['b'*64]),dict(namespace='DECLARED_INITIAL',sha256=['b'*64])],
        seed_ranges=[dict(source='pool/RESETS_MATERIALIZED.json',field='$.resets[*].seed',low=12,high=13)])),['$.registry'])
    put('plans/OUTPUT_CONTRACT.json',dict(experiment=dict(evaluation_root_ids=list(range(100,148)))),['$.experiment'])
    put('reports/finite_chain/common.py',"UNKNOWN = ['2036103200/home/24_7101','2036103204/home/24_7101']\nraise RuntimeError('must not execute')\n")
    while len(sources)<52:put(f'bounded/meta_{len(sources):02}.json',dict(version=1))
    audit=dict(sources=sources)
    proofs=[]
    rows=[dict(root_id=f'a03-r{i:02}',reset_seed=200+i,condition='home',physical_root_sha256=f'{i:064x}',
               snapshot_sha256=f'{i+50:064x}',truth={'never_project':'privileged'},initial_success=True) for i in range(1,25)]
    for rel in c.ACCEPTANCES:
        path=root/rel;path.parent.mkdir(parents=True,exist_ok=True)
        body=json.dumps(dict(result=dict(roots=rows,episodes='DO_NOT_TRAVERSE_OUTCOMES'))).encode();path.write_bytes(body)
        proofs.append(dict(path=rel,bytes=len(body),sha256=hashlib.sha256(body).hexdigest()))
    ledger=root/'evidence/EVIDENCE_LEDGER.csv';ledger.parent.mkdir()
    def write_ledger():
        with ledger.open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=['path','bytes','sha256']);writer.writeheader();writer.writerows(proofs)
    write_ledger()
    return audit,ledger,proofs,write_ledger


class CollectorTests(unittest.TestCase):
    def test_wildcard_and_unresolved_selector(self):
        self.assertEqual(c.select({'x':[{'seed':1},{'seed':2}]},'$.x[*].seed'),[1,2])
        self.assertEqual(c.select({'x':[4]},'$.x[0]'),[4])
        for bad in ['$.x..seed','$[?(@.outcome)]','$.missing']:
            with self.assertRaises(ValueError):c.select({'x':[]},bad)

    def test_role_partition_never_uses_count_or_training_rng_as_reset(self):
        for field in ['$.max_probe','$.count','$.evaluation.base_seed','$.mystery.seed']:
            self.assertEqual(c.seed_role(field,'source.json'),'UNRESOLVED_PARAMETER')
        for field in ['$.policy_seed','$.query_seed','$.model.seed','$.training_seed']:
            self.assertEqual(c.seed_role(field,'source.json'),'POLICY_OR_TRAINING_RNG')
        self.assertEqual(c.seed_role('$.roots[*].reset_seed','source.json'),'RESET_SEED_EXPLICIT')
        self.assertEqual(c.merge_ranges([(1,2),(3,3),(8,9),(2,2)]),[[1,3],[8,9]])

    def test_complete_synthetic_whitelist_namespace_and_unknown_projection(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);audit,ledger,_,_=fixtures(root);result=c.collect(root,audit,ledger)
            self.assertEqual(len(result['sources']),56)
            self.assertEqual(len(result['a03_actual_identities']),24)
            self.assertFalse(result['allphysicalcomplete'])
            self.assertEqual(result['preserved_UNKNOWN_ids'],['2036103200/home/24_7101','2036103204/home/24_7101'])
            ns={x['namespace']:x for x in result['physical_hash_unions']}
            self.assertEqual(ns['RESET_NPZ']['values'],ns['DECLARED_INITIAL']['values'])
            self.assertNotEqual(ns['RESET_NPZ']['namespace'],ns['DECLARED_INITIAL']['namespace'])
            self.assertIn([100,147],result['typed_seed_ranges']['RESET_SEED_EXPLICIT'])
            self.assertIn([999,999],result['typed_seed_ranges']['POLICY_OR_TRAINING_RNG'])
            self.assertNotIn([999,999],result['typed_seed_ranges']['RESET_SEED_EXPLICIT'])
            self.assertTrue(result['unresolved_selectors'])
            self.assertNotIn('never_project',json.dumps(result))
            self.assertTrue(all(not Path(x['path']).is_absolute() for x in result['sources']))

    def test_any_source_hash_substitution_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);audit,ledger,_,_=fixtures(root)
            (root/audit['sources'][0]['path']).write_text('{}')
            with self.assertRaisesRegex(ValueError,'byte proof'):c.collect(root,audit,ledger)

    def test_a03_locked_hash_and_cross_shard_conflict(self):
        for update_ledger in [False,True]:
            with tempfile.TemporaryDirectory() as directory:
                root=Path(directory);audit,ledger,proofs,write=fixtures(root)
                path=root/c.ACCEPTANCES[-1];value=json.loads(path.read_bytes())
                value['result']['roots'][0]['physical_root_sha256']='f'*64
                body=json.dumps(value).encode();path.write_bytes(body)
                if update_ledger:
                    proofs[-1].update(bytes=len(body),sha256=hashlib.sha256(body).hexdigest());write()
                with self.assertRaisesRegex(ValueError,'conflict' if update_ledger else 'byte proof'):
                    c.collect(root,audit,ledger)

    def test_a03_merging_checks_same_root_seed_condition_and_hash(self):
        row=dict(root_id='same',reset_seed=1,condition='home',physical_root_sha256='a'*64,snapshot_sha256='b'*64)
        existing={};c.merge_a03(existing,[row]);c.merge_a03(existing,[row]);self.assertEqual(len(existing),1)
        with self.assertRaises(ValueError):c.merge_a03(existing,[dict(row,reset_seed=2)])


if __name__=='__main__':unittest.main()
