"""Actual disk round trips and corruption/space fault fixtures; CPU only."""
from copy import deepcopy
from types import SimpleNamespace
import hashlib,json,zlib
import numpy as np
import pytest
from research.skill_recovery import common
from research.multiroot_correction import codec,storage,config,data,rollouts
from test_multiroot_correction_rollouts import world,case_fixture


def cfg(tmp_path,monkeypatch,prepare=True):
    monkeypatch.setattr(common,'ROOT',tmp_path)
    raw=np.arange(4096,dtype=np.uint8);source=tmp_path/'bound.npz';common.atomic_npz(source,native_data_bytes=raw)
    s=dict(codec=codec.VERSION,max_native_bytes=codec.MAX_NATIVE,anchor_source_npz='bound.npz',anchor_source_npz_sha256=common.sha256_file(source),
        anchor_native_sha256=codec.sha(raw.tobytes()),anchor_length=len(raw),free_floor_bytes=512,safe_unit_write_bytes=256)
    c=dict(digest='codec_fixture',storage=s,inputs={'bound.npz':s['anchor_source_npz_sha256']})
    if prepare:codec.anchor(tmp_path/'run',c,create=True)
    return c,raw


@pytest.mark.parametrize('length',[19,4096,6000])
def test_disk_roundtrip_variable_tail_and_unchanged_other_fields(tmp_path,monkeypatch,length):
    c,base=cfg(tmp_path,monkeypatch);run=tmp_path/'run'
    raw=np.random.default_rng(9).integers(0,256,length,dtype=np.uint8)
    a=dict(native_data_bytes=raw,cam_top=np.arange(12,dtype=np.uint8).reshape(2,2,3),metadata_json=np.asarray('unchanged'))
    packed=codec.pack(run,c,a);codec.commit(run,c,'packets','one',dict(contract_digest=c['digest']),packed)
    row,saved=common.episode_unit(run,'packets','one');decoded=codec.unpack(run,c,saved)
    assert set(decoded)==set(a)
    for k in a:np.testing.assert_array_equal(decoded[k],a[k])
    assert len(list((run/'native_anchor').glob('*.npz')))==1
    assert codec.commit(run,c,'packets','one',row,packed)[0]==row
    with pytest.raises(ValueError,match='different contents'):codec.commit(run,c,'packets','one',dict(other=True),packed)


def test_anchor_missing_corrupt_and_no_external_path_fallback(tmp_path,monkeypatch):
    c,raw=cfg(tmp_path,monkeypatch);run=tmp_path/'run';packed=codec.pack(run,c,dict(native_data_bytes=raw))
    path,receipt=codec._paths(run,c);original=path.read_bytes()
    path.unlink()
    with pytest.raises(ValueError,match='absent'):codec.unpack(run,c,packed)
    path.write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='checksum'):codec.unpack(run,c,packed)
    path.write_bytes(original);receipt.unlink()
    with pytest.raises(ValueError,match='receipt missing'):codec.unpack(run,c,packed)
    altered=deepcopy(c);altered['storage']['anchor_native_sha256']='../external'
    with pytest.raises(ValueError):codec.unpack(run,altered,packed)


@pytest.mark.parametrize('change',['delta','length','version','anchor','truncated','trailing','raw_hash'])
def test_bad_delta_metadata_is_rejected_with_bounded_decompression(tmp_path,monkeypatch,change):
    c,raw=cfg(tmp_path,monkeypatch);run=tmp_path/'run';packed=codec.pack(run,c,dict(native_data_bytes=raw))
    m=json.loads(str(packed['native_codec_json']));z=packed['native_delta_z'].tobytes()
    if change=='delta':z=z[:-1]+bytes([z[-1]^1])
    if change=='length':m['length']=2**60
    if change=='version':m['codec']='unknown'
    if change=='anchor':m['anchor_sha256']='0'*64
    if change=='truncated':z=z[:-3]
    if change=='trailing':z+=zlib.compress(b'unexpected second stream')
    if change=='raw_hash':m['native_sha256']='0'*64
    # Valid outer checksum must not hide invalid compression/version/length/SHA.
    m['delta_sha256']=codec.sha(z);packed.update(native_codec_json=np.asarray(json.dumps(m)),native_delta_z=np.frombuffer(z,np.uint8))
    with pytest.raises((ValueError,zlib.error)):codec.unpack(run,c,packed)


def test_anchor_receipt_interruption_and_orphan_packet_never_silently_commit(tmp_path,monkeypatch):
    c,raw=cfg(tmp_path,monkeypatch,prepare=False);run=tmp_path/'run';original=common.write_json
    def interrupted(path,value):
        if 'native_anchor' in str(path):raise RuntimeError('fixture interruption before anchor receipt')
        original(path,value)
    monkeypatch.setattr(common,'write_json',interrupted)
    with pytest.raises(RuntimeError):codec.anchor(run,c,create=True)
    assert list((run/'native_anchor').glob('*.npz')) and not list((run/'native_anchor').glob('*.json'))
    monkeypatch.setattr(common,'write_json',original)
    codec.anchor(run,c,create=True)
    packed=codec.pack(run,c,dict(native_data_bytes=raw))
    np.testing.assert_array_equal(codec.unpack(run,c,packed)['native_data_bytes'],raw)
    def broken_receipt(path,value):
        if str(path).endswith('.json') and 'packets' in str(path):raise RuntimeError('fixture before packet receipt')
        original(path,value)
    monkeypatch.setattr(common,'write_json',broken_receipt)
    with pytest.raises(RuntimeError):codec.commit(run,c,'packets','one',dict(contract_digest=c['digest']),packed)
    assert common.episode_unit(run,'packets','one') is None
    monkeypatch.setattr(common,'write_json',original)
    codec.commit(run,c,'packets','one',dict(contract_digest=c['digest']),packed)
    np.testing.assert_array_equal(codec.unpack(run,c,common.episode_unit(run,'packets','one')[1])['native_data_bytes'],raw)


def test_large_incompressible_delta_is_kept_not_replaced_by_new_anchor(tmp_path,monkeypatch):
    c,raw=cfg(tmp_path,monkeypatch);run=tmp_path/'run'
    large=np.random.default_rng(4).integers(0,256,1024*1024,dtype=np.uint8)
    a=codec.pack(run,c,dict(native_data_bytes=large));assert len(a['native_delta_z'])>40004
    codec.commit(run,c,'packets','large',dict(contract_digest=c['digest']),a)
    np.testing.assert_array_equal(codec.unpack(run,c,common.episode_unit(run,'packets','large')[1])['native_data_bytes'],large)
    assert len(list((run/'native_anchor').glob('*.npz')))==1


def test_space_guard_stops_before_new_work_but_preserves_committed_unit(tmp_path,monkeypatch):
    c,raw=cfg(tmp_path,monkeypatch);run=tmp_path/'run'
    p=codec.pack(run,c,dict(native_data_bytes=raw));codec.commit(run,c,'packets','one',dict(contract_digest=c['digest']),p)
    before={v.name:v.read_bytes() for v in (run/'units/packets').iterdir()}
    with pytest.raises(storage.StorageLow):storage.check(run,c,usage=lambda p:SimpleNamespace(free=767))
    storage.check(run,c,usage=lambda p:SimpleNamespace(free=768))
    assert before=={v.name:v.read_bytes() for v in (run/'units/packets').iterdir()}
    assert common.read_json(run/'STORAGE_SAFETY.json')['status']=='STORAGE_SAFETY_STOP'


def test_end_packet_passes_original_native_arrays_to_unchanged_decoder(tmp_path,monkeypatch):
    c,raw=cfg(tmp_path,monkeypatch);run=tmp_path/'run'
    a=dict(native_data_bytes=raw,cam_top=np.zeros((2,3,3,3),np.uint8),integration=np.arange(130),metadata_json=np.asarray('unchanged'))
    packed=codec.pack(run,c,a);seen=[]
    monkeypatch.setattr(data.native_entry,'from_arrays',lambda value:seen.append(value) or value)
    actual=data.end_packet({'end__'+k:v for k,v in packed.items()},run,c)
    assert seen and set(actual)==set(a)
    for n in a:np.testing.assert_array_equal(actual[n],a[n])


def test_native_delta_chunk_stop_resume_keeps_complete_unit_and_no_action_replay(tmp_path,world,monkeypatch):
    b,s,initial,success,calls=world;run=tmp_path/'run'
    c,l,case=case_fixture(run,'source',0,78)
    bound,_=cfg(tmp_path,monkeypatch);c.update(storage=bound['storage'],inputs=bound['inputs'])
    old_arrays=rollouts.native_entry.arrays
    def arrays(packet):
        return dict(old_arrays(packet),native_data_bytes=np.full(8192,packet['current_step'],np.uint8))
    monkeypatch.setattr(rollouts.native_entry,'arrays',arrays)
    def pause_after_first(run,phase,**values):
        if values.get('episode_step')==6:(run/'STOP').write_text('fixture scope only')
    monkeypatch.setattr(rollouts,'progress',pause_after_first)
    from research.multiroot_correction.runtime import Ledger,Paused
    with pytest.raises(Paused):rollouts.run(c,l,case,initial(0),b,lambda:s,fresh=True)
    assert calls==[0] and l.state['actual_live_controls']==6 and l.state['pending_live'] is None
    pointer=data.index(run,case['key']);_,chunk=common.episode_unit(run,'roll_chunks',pointer['last_key'])
    packet=data.end_packet(chunk,run,c);assert packet['current_step']==6
    l.close();(run/'STOP').unlink()
    monkeypatch.setattr(rollouts,'progress',lambda *a,**k:None)
    ledger=Ledger(run,c);row,a=rollouts.run(c,ledger,case,None,b,lambda:s)
    assert row['controls']==78 and calls==list(range(0,78,6))
    assert ledger.state['actual_live_controls']==78 and ledger.state['used']['native_restores']==1
    ledger.close()


def test_space_guard_is_checked_before_reserving_forward_or_action(tmp_path,monkeypatch):
    c,l,case=case_fixture(tmp_path,'source',0,78)
    c['storage']=dict(free_floor_bytes=10**30,safe_unit_write_bytes=256)
    with pytest.raises(storage.StorageLow):l.begin_live('never',0,6,'roll_chunks')
    with pytest.raises(storage.StorageLow):l.begin_forward('queries','never','student_calls',{})
    assert l.state['used']['live_controls']==l.state['used']['student_calls']==0
    assert l.state['pending_live'] is l.state['pending_forward'] is None
    l.close()


def test_anchor_source_cannot_escape_bound_project_or_change_binding(tmp_path,monkeypatch):
    c,raw=cfg(tmp_path,monkeypatch)
    for name in ('../outside.npz',str(tmp_path/'absolute.npz'),'not_bound.npz'):
        bad=deepcopy(c);bad['storage']['anchor_source_npz']=name
        with pytest.raises(ValueError):codec.pack(tmp_path/'run',bad,dict(native_data_bytes=raw))
