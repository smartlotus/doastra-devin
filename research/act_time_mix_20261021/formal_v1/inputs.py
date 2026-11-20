"""Formal MX inputs; engineering assets never satisfy this reader."""
import copy
import numpy as np
from research.pusht_act_pool_20261021.portable_unit.manifest import read, sha, digest, inside, verify
from research.pusht_act_pool_20261021.portable_unit.dataset_adapter import Dataset, CONDITIONS, validate_selection, check_stats
from research.act_time_mix_20261021.driver import paired_numpy, batch_hash

NATIVE_CAPS=dict(live_controls=24000,live_physics=1200000,scientific_reset=24,
                 forward_calls=24,renders=48048,neural_calls=4008,
                 model_constructors=24,data_constructors=48,renderer_constructors=24)


def specification(c):
    expected = dict(schema='mx01.formal.v1', seed=7101, arms={'C0': 0., 'C1': .1},
                    updates_per_arm=250, total_updates=500, batch=4, accumulation=1,
                    horizon=16, query_interval=6, temporal_ensemble=False,
                    conditions=list(CONDITIONS), expected_episodes=24, expected_pairs=12)
    if any(c.get(k) != v for k, v in expected.items()):
        raise ValueError('Formal scientific scope differs')
    if c.get('native_caps')!=NATIVE_CAPS or c.get('automatic_replacement') is not False:
        raise ValueError('Explicit cumulative native caps/no automatic replacement required')
    return c


def asset(root, ref):
    if not isinstance(ref, dict):
        raise ValueError('UNBOUND asset')
    p = inside(root, ref['path'])
    if not p.is_file() or p.stat().st_size != ref['bytes'] or sha(p) != ref['sha256']:
        raise ValueError('Missing/changed exact asset: ' + ref['path'])
    return p


def ready(root, c):
    specification(c)
    missing = [k for k in ('data', 'data_admission', 'data_provider', 'initial_model', 'development_roots', 'root_registration', 'evaluator', 'world', 'scene', 'native_assets', 'prefix') if c.get(k) is None]
    if missing:
        raise ValueError('UNBOUND: ' + ', '.join(missing))
    for key in ('observation_gate','fixture_reader','rules','fixture','native_environment'):
        asset(root,c['prefix'][key])
    roots = c['development_roots']
    if len(roots) != 6 or len(set(roots)) != 6 or any(type(x) is not int for x in roots):
        raise ValueError('Exactly six registered development roots required')
    registration_receipt = read(asset(root, c['root_registration']))
    registration = registration_receipt['reservation']
    # Owner maps the central receipt to this exact immutable record; no global
    # non-exposure claim is inferred from local absence.
    if (registration['owner_thread'] != '01a15f00-70bc-78e2-a595-8e064a81be57'
            or registration['roles']['development'] != roots
            or registration['status'] != 'RESERVED_WITH_DISCLOSED_COVERAGE'
            or not registration_receipt.get('index_sha256_at_issue') or registration.get('unresolved')):
        raise ValueError('Central reservation mapping not bound')
    manifest_path = asset(root, c['data'])
    m = verify(manifest_path.parent)
    admission = read(asset(root,c['data_admission']))
    provider = read(asset(root,c['data_provider']))
    transport_proof=read(asset(root,c['data_transport_receipt'])) if c.get('data_transport_receipt') is not None else None
    if transport_proof is None and c.get('data_materialization')=='CLOUD_VERIFIED_INPUTS':
        transport_proof=read(inside(root,'MX_DATA_RESTORE_RECEIPT.json'))
    validate_delivery(admission,provider,m,sha(manifest_path),transport_proof=transport_proof)
    validate_selection(m, manifest_path.parent)
    check_stats(manifest_path.parent, m)
    if set(roots) & (set(r['root'] for r in m['episodes']) | set(m['experiment']['evaluation_root_ids'])):
        raise ValueError('Development overlaps training/mainline evaluation')
    initial = c['initial_model']
    if (initial.get('model_id'), initial.get('dose'), initial.get('seed'), initial.get('step')) != ('96_7101', 96, 7101, 5000):
        raise ValueError('Predeclared trained large96 seed7101 final5000 required')
    if initial['data_contract_id'] != m['contract_id'] or initial['stats_sha256'] != digest(m['stats']):
        raise ValueError('Initial model/data/statistics provenance differs')
    for key in ('checkpoint', 'receipt', 'config', 'backbone', 'manifest', 'provider'):
        asset(root, initial[key])
    model_manifest=read(asset(root,initial['manifest']))
    model_provider=read(asset(root,initial['provider']))
    if (model_manifest.get('model_id'),model_manifest.get('dose'),model_manifest.get('seed'),model_manifest.get('step'))!=('96_7101',96,7101,5000):
        raise ValueError('Formal model manifest identity differs')
    comparisons=dict(data_manifest_sha256=sha(manifest_path),normalization_sha256=digest(m['stats']),
                     config_sha256=initial['config']['sha256'],checkpoint_sha256=initial['checkpoint']['sha256'],
                     checkpoint_bytes=initial['checkpoint']['bytes'],provider_ref_sha256=initial['provider']['sha256'],
                     final_receipt_sha256=initial['receipt']['sha256'],selection_sha256=admission['selection_sha256'])
    if any(model_manifest.get(k)!=v for k,v in comparisons.items()):
        raise ValueError('Formal model manifest/data/source binding differs')
    if (model_provider.get('tier')!='PROVIDER_API_FULL_BYTE_SHA256_READBACK'
            or model_provider.get('sha256')!=initial['checkpoint']['sha256']
            or model_provider.get('bytes')!=initial['checkpoint']['bytes']):
        raise ValueError('Formal checkpoint provider readback differs')
    receipt = read(asset(root, initial['receipt']))
    if (receipt.get('status') != 'COMMITTED' or receipt.get('step') != 5000
            or receipt.get('sha256') != initial['checkpoint']['sha256']
            or receipt.get('identity') != initial['checkpoint_identity']):
        raise ValueError('Actual formal checkpoint receipt differs')
    asset(root,c['evaluator'])
    if c.get('legal_metric') is None:
        raise ValueError('UNBOUND legal metric/denominator')
    ds = Dataset(manifest_path.parent, m, m['data']['large_episode_ids'])
    sampler = PairedSampler(ds.rows, c['seed'])
    indices = sampler.draw()
    current, past = paired_numpy(ds, indices)
    proof = dict(data_contract_id=m['contract_id'], statistics_sha256=digest(m['stats']),
                 current=batch_hash(current), past=batch_hash(past), indices=indices)
    return ds, m, proof


def validate_delivery(admission, provider, manifest, manifest_sha256,*,transport_proof=None):
    """Consume DATA_HANDOFF_CONTRACT, never EXPORT_INPUTS_PREPARED."""
    schema=provider.get('transport_schema')
    if schema=='doastra.ordered-tar-shards.v1':
        if transport_proof is None:
            raise ValueError('UNSUPPORTED_ORDERED_TAR_SHARDS: actual verified descriptor/part reassembly receipt not bound; descriptor is not tar')
        from .data_transport import verified_proof
        verified_proof(provider,transport_proof)
    elif schema is not None or any(k in provider for k in ('descriptor','parts','artifact')):
        raise ValueError('Unsupported or ambiguous dataset transport; no single-file fallback')
    if schema is None and provider.get('tier')!='PROVIDER_API_FULL_BYTE_SHA256_READBACK':
        raise ValueError('Actual provider publication/readback required')
    validate_metadata(admission,provider,manifest,manifest_sha256)


def validate_metadata(admission,provider,manifest,manifest_sha256):
    """Publication identity only; never substitutes for ready() on real arrays."""
    expected=dict(status='PASS_FULL192_AUDIT_PORTABLE96_BASE24_STATS',registered=192,
                  new_attempted=32,new_raw_audited=32,old_raw_audited=112)
    if any(admission.get(k)!=v for k,v in expected.items()):
        raise ValueError('Actual full192 admission not delivered')
    if len(manifest['data']['large_episode_ids'])!=96 or len(manifest['data']['small_episode_ids'])!=24:
        raise ValueError('Actual nested24/96 selection required')
    if not provider.get('post_release_readback_receipt'):
        raise ValueError('Actual provider publication/readback required')
    for record in (admission,provider):
        if (record.get('manifest_sha256')!=manifest_sha256
                or record.get('normalization_sha256')!=digest(manifest['stats'])
                or record.get('pool_contract_id')!=manifest['data']['pool_contract_id']):
            raise ValueError('Dataset admission/provider identity mismatch')
    if provider.get('manifest_contract_id')!=manifest['contract_id'] or provider.get('collection_contract_id')!=admission.get('collection_contract_id'):
        raise ValueError('Dataset source contract mismatch')


class PairedSampler:
    """Same three independent streams in both arms; anchors uniform on [1,N)."""
    def __init__(self, rows, seed):
        self.rows = rows
        if any(type(r['steps']) is not int or r['steps'] < 2 for r in rows):
            raise ValueError('Every training episode must have a legal past/current pair')
        self.pools = [[i for i, r in enumerate(rows) if r['condition'] == c] for c in CONDITIONS]
        if any(not p for p in self.pools):
            raise ValueError('Both conditions required')
        self.identity = digest(dict(rows=[(r['id'], r['root'], r['steps'], r['condition']) for r in rows], seed=seed))
        self.rngs = [np.random.default_rng(np.random.SeedSequence([seed, o])) for o in (201020, 201021, 201022)]
        self.calls = 0
        self.exposure = [0] * len(rows)

    def draw(self):
        if self.calls >= 250:
            raise ValueError('250 updates exhausted')
        conditions = self.rngs[0].integers(0, 2, size=4)
        episodes = self.rngs[1].random(4)
        anchors = self.rngs[2].random(4)
        result = []
        for condition, u, v in zip(conditions, episodes, anchors):
            pool = self.pools[int(condition)]
            ep = pool[min(len(pool)-1, int(u*len(pool)))]
            t = 1 + min(self.rows[ep]['steps']-2, int(v*(self.rows[ep]['steps']-1)))
            result.append((ep, t)); self.exposure[ep] += 1
        self.calls += 1
        return result

    def state(self):
        return dict(identity=self.identity, calls=self.calls, exposure=list(self.exposure),
                    rngs=[copy.deepcopy(x.bit_generator.state) for x in self.rngs])

    def restore(self, value):
        if (value['identity'] != self.identity or type(value['calls']) is not int
                or not 0 <= value['calls'] <= 250 or len(value['exposure']) != len(self.rows)
                or any(type(x) is not int or x < 0 for x in value['exposure'])
                or sum(value['exposure']) != 4*value['calls'] or len(value['rngs']) != 3):
            raise ValueError('Sampler identity/cursor/exposure differs')
        for rng, saved in zip(self.rngs, value['rngs']):
            rng.bit_generator.state = copy.deepcopy(saved)
        self.calls = value['calls']; self.exposure = list(value['exposure'])
