"""Synthetic source/read-binding tests; no native state is deserialized."""
from dataclasses import dataclass
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest


SOURCE=Path(__file__).resolve().parents[2]/'research/ab_a_next/historical_source_bridge.py'
spec=importlib.util.spec_from_file_location('historical_source_bridge_test_module',SOURCE)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def make(directory):
    cuts=[];saved=[]
    for head in (6101,6102):
        cut_id=f'synthetic-{head}';slot=dict(cut_id=cut_id,root_id=f'synthetic-root-{head}',head=head,control=7,source_id=f'fte{head}')
        native_path=directory/f'CUT_{cut_id}.npz';native_path.write_bytes(b'SYNTHETIC_NOT_NPZ')
        queue=dict(old='synthetic-old',new='synthetic-new');rng=dict(policy='synthetic-policy-rng')
        identity=dict(slot=slot,native_sha256=hashlib.sha256(native_path.read_bytes()).hexdigest(),
            queue_sha256=module.canonical(queue),rng_sha256=module.canonical(rng),source_sha256=str(head%10)*64)
        meta=dict(cut_identity=identity,queue=queue,rng=rng)
        metadata_path=directory/f'CUT_{cut_id}.json';metadata_path.write_text(json.dumps(meta),encoding='utf8')
        pin=lambda p:dict(name=p.name,bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        cuts.append(dict(cut_id=cut_id,**{k:slot[k] for k in ('root_id','head','control','source_id')},source_sha256=identity['source_sha256'],metadata=pin(metadata_path),native=pin(native_path)))
        saved.append((identity,meta,native_path))
    admission=dict(source_run_id=module.SOURCE_RUN,source_binding=module.SOURCE_BINDING,
        source_archive_sha256=module.SOURCE_ARCHIVE_SHA,codec_sha256=module.CODEC_SHA,
        engineering_only=True,source_mutation_allowed=False,cuts=cuts)
    run=dict(run_id='synthetic-new-qualification',binding='c'*64,mode='A2_NATIVE_QUALIFICATION',source_admission=admission,
        source_hashes={str(row['head']):row['source_sha256'] for row in cuts})
    calls=[]
    def restore(decoder,budget,*arguments):
        calls.append((decoder['binding'],budget.spec['binding']))
        return 'synthetic-current','synthetic-rng'
    backend=NS(restore_cut_state=restore,query='unchanged-query')
    bridge=module.HistoricalSourceBridge(backend,source_directory=directory,admission=admission)
    return bridge,run,NS(spec=run),saved,calls


class SourceBridge(unittest.TestCase):
    def test_original_decoder_binding_and_new_ledger_are_both_preserved(self):
        with tempfile.TemporaryDirectory() as path:
            bridge,run,budget,saved,calls=make(Path(path))
            result=bridge.restore_cut_state(run,budget,None,None,None,saved[0],'synthetic')
            self.assertEqual(result,('synthetic-current','synthetic-rng'))
            self.assertEqual(calls,[(module.SOURCE_BINDING,'c'*64)])
            self.assertEqual(run['binding'],'c'*64)
            self.assertEqual(bridge.query,'unchanged-query')

    def test_source_tamper_wrong_head_and_source_run_reuse_refused(self):
        with tempfile.TemporaryDirectory() as path:
            bridge,run,budget,saved,calls=make(Path(path))
            altered=dict(run,binding=module.SOURCE_BINDING)
            with self.assertRaisesRegex(ValueError,'distinct new'):bridge.restore_cut_state(altered,NS(spec=altered),None,None,None,saved[0],'x')
            run['source_hashes']['6101']='f'*64
            with self.assertRaisesRegex(ValueError,'policy head'):bridge.restore_cut_state(run,budget,None,None,None,saved[0],'x')
            run['source_hashes']['6101']=saved[0][0]['source_sha256']
            saved[0][2].write_bytes(b'CORRUPTED')
            with self.assertRaisesRegex(ValueError,'byte proof'):bridge.restore_cut_state(run,budget,None,None,None,saved[0],'x')
            self.assertEqual(calls,[])


if __name__=='__main__':unittest.main()
