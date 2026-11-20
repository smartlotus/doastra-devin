"""Read an admitted historical cut under its original binding, without migration.

The source decoder sees the old binding; the caller's budget, new checkpoints
and output remain bound to the new engineering run. Source bytes never change.
"""
from dataclasses import asdict, is_dataclass
import hashlib
import json
from pathlib import Path


SOURCE_RUN='ab_a_a04_pair_20261111_002'
SOURCE_BINDING='ad535940bd6c10a25af87bf4291f2705395d31038bac66d5f48ce779fc6bc637'
SOURCE_ARCHIVE_SHA='b7655b48225894ad0447d84571207cca5a6cd53c4e6702058344225c5d43081a'
CODEC_SHA='5a58830010b41de6f5e3964855e73cb4e7e22d9535a6a1de64f5832cababd93d'


def require(condition,message):
    if not condition:raise ValueError(message)


def canonical(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def proof(path,expected):
    path=Path(path)
    require(path.name==expected['name'] and path.is_file(),'Source member path differs')
    body=path.read_bytes()
    require(len(body)==expected['bytes'] and hashlib.sha256(body).hexdigest()==expected['sha256'],'Source member byte proof differs')
    return body


class HistoricalSourceBridge:
    """Thin native-helper projection for the explicitly admitted engineering cuts."""
    def __init__(self,native,*,source_directory,admission):
        self.native=native
        self.directory=Path(source_directory).resolve()
        self.admission=admission
        require(admission['source_run_id']==SOURCE_RUN and admission['source_binding']==SOURCE_BINDING
                and admission['source_archive_sha256']==SOURCE_ARCHIVE_SHA and admission['codec_sha256']==CODEC_SHA,
                'Exact original source/runtime admission required')
        require(admission['engineering_only'] is True and admission['source_mutation_allowed'] is False,
                'Historical input is read-only engineering evidence')
        require(len(admission['cuts'])==2 and len({row['cut_id'] for row in admission['cuts']})==2
                and {row['head'] for row in admission['cuts']}=={6101,6102},'Two exact source heads/cuts required')
        self.cuts={row['cut_id']:row for row in admission['cuts']}

    def __getattr__(self,name):
        # query, step, PlanSpec, Journal, Boundary, RNG and window are unchanged.
        return getattr(self.native,name)

    def restore_cut_state(self,spec,budget,env,mj,codec,saved_cut,label):
        require(spec['mode']=='A2_NATIVE_QUALIFICATION' and spec['binding']!=SOURCE_BINDING,
                'A distinct new engineering binding is required')
        require(spec['source_admission']==self.admission,'Frozen source admission differs')
        require(budget.spec['run_id']==spec['run_id'] and budget.spec['binding']==spec['binding'],
                'New cumulative ledger belongs to another run')
        cut,meta,path=saved_cut
        identity=asdict(cut) if is_dataclass(cut) else cut
        require(type(identity) is dict and identity['slot']['cut_id'] in self.cuts,'Cut not in exact engineering admission')
        allowed=self.cuts[identity['slot']['cut_id']]
        slot=identity['slot']
        require(slot['root_id']==allowed['root_id'] and slot['head']==allowed['head']
                and slot['control']==allowed['control'] and slot['source_id']==allowed['source_id'],
                'Historical source slot differs')
        require(spec['source_hashes'][str(slot['head'])]==identity['source_sha256']==allowed['source_sha256'],
                'Frozen policy head differs from the historical cut')
        path=Path(path).resolve()
        require(path.parent==self.directory,'Source cut escapes the admitted archive directory')
        original=proof(self.directory/allowed['metadata']['name'],allowed['metadata'])
        require(json.loads(original)==meta and meta['cut_identity']==identity,'Cut metadata differs from original member')
        require(canonical(meta['queue'])==identity['queue_sha256'] and canonical(meta['rng'])==identity['rng_sha256'],
                'Historical queue/RNG identity differs')
        proof(path,allowed['native'])
        require(allowed['native']['sha256']==identity['native_sha256'],'Native source identity differs')
        # This does not relabel or rewrite the source. Its original decoder is
        # explicitly given its original binding; budget/spec output stay new.
        decoder_spec=dict(spec,binding=SOURCE_BINDING)
        return self.native.restore_cut_state(decoder_spec,budget,env,mj,codec,saved_cut,label)
