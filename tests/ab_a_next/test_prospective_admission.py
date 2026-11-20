"""Synthetic-only pure admission checks; no real pool or native execution."""
import copy

import numpy as np
import unittest
import re
from contextlib import contextmanager
from unittest.mock import patch


def cases(name,values):
    def decorate(function):
        function.parameter_cases=(name,values)
        return function
    return decorate


@contextmanager
def expect_error(kind,match=None):
    try:
        yield
    except kind as error:
        if match is not None and not re.search(match,str(error)):
            raise AssertionError("Unexpected error message: "+str(error)) from error
    else:
        raise AssertionError("Expected "+kind.__name__)

from research.ab_a_next import prospective_admission as p


class SyntheticEvidence:
    def __init__(self):
        self.sources=[dict(id='SYNTHETIC_ONLY',path='synthetic-fixture.json',bytes=123,sha256='a'*64)]
        self.index=[]

    def bind(self,record,kind):
        selector='$.synthetic['+str(len(self.index))+']'
        self.index.append(dict(source_id='SYNTHETIC_ONLY',selector=selector,kind=kind,record_sha256=p.canonical_sha256(record)))
        return dict(record=record,evidence=dict(source_id='SYNTHETIC_ONLY',selector=selector))


def fields(x=.25):
    values={k:np.zeros(shape,dtype=np.int64 if k=='wrapper_step' else np.float64) for k,shape in p.SHAPES.items()}
    values['time']=np.asarray(76.026)
    values['qpos'][6:9]=[x,0.,.01];values['qpos'][9]=1.
    values['mocap_quat'][0,0]=1.
    return {k:v.tolist() for k,v in values.items()}


def digest(raw):
    return p.field_hash(p._native_fields(raw),p.FIELDS)


def reference(raw=None,seed=10,original=None):
    raw=raw or fields()
    return dict(reset_seed=seed,native_fields=raw,original_vector_sha256=original or digest(raw),native_vector_sha256=digest(raw),
        configuration_matches=True,per_configuration_field_max_abs_error=dict(qpos=0.,target_body_position=0.),time=76.026,wrapper_step=0)


def setup_catalog(*,unresolved=(),actual=None,virtual=()):
    auth=SyntheticEvidence()
    rows=[auth.bind(r,'ACCEPTED_NATIVE_REFERENCE') for r in (actual or [reference()])]
    reservations=auth.bind(dict(role='NUMERIC_RESET_RESERVATION',seed_ranges=[[10,20]]),'NUMERIC_RESET_RESERVATIONS')
    resolutions=[]
    required=['SYNTHETIC_HISTORY']+list(unresolved)
    resolutions.append(auth.bind(dict(scope='SYNTHETIC_HISTORY',context=p.CONTEXT,source_ids=['SYNTHETIC_ONLY'],
        method='Synthetic fixture only; never real scientific coverage'),'CONTEXT_COVERAGE'))
    coverage=auth.bind(dict(scope_id='SYNTHETIC_FULL_SCOPE',required=required,resolutions=resolutions,
        unresolved=[dict(scope=s,reason='Explicit unresolved historical context') for s in unresolved],
        global_limitations=['Unregistered/teacher exposure is not established']),'DECLARED_SCOPE')
    virtual_rows=[auth.bind(r,'SOURCE_SUPPORTED_PROJECTION') for r in virtual]
    catalog=p.build_catalog(rows,reservations,p.CONTEXT,auth.sources,auth.index,coverage,virtual_rows)
    auth.bind(catalog,'EXCLUSION_CATALOG')
    return auth,catalog


def candidate(auth,*,raw=None,seed=99,context=None):
    raw=raw or fields(.28)
    return auth.bind(dict(id='synthetic-new',reset_seed=seed,native_fields=raw,native_vector_sha256=digest(raw),
        context=context or p.CONTEXT,provenance=dict(source_ids=['SYNTHETIC_ONLY'],method='synthetic actual-native fixture')),'ACTUAL_NATIVE_CANDIDATE')


def evaluate(auth,catalog,row,**kwargs):
    return p.evaluate_candidate(catalog,row,auth.sources,auth.index,**kwargs)


def test_scoped_capture_veto_and_precheck_preserve_historical_unknown():
    from research.ab_a_next import scoped_admission as scoped

    auth, catalog = setup_catalog(unresolved=('SYNTHETIC_UNRESOLVED',))
    auth.sources.append(dict(id='CAPTURE_FIXTURE', path=scoped.CONFIGURATIONS_NAME, bytes=100, sha256='a'*64))
    members, ordered, rows = [], [], []
    configuration = {key: fields(.28)[key] for key in p.CONFIG}
    for index, seed in enumerate(range(100, 150)):
        cohort = 'G03' if index < 25 else 'G04'
        member = dict(name=f'captures/{seed}.npz', bytes=200, sha256='b'*64)
        members.append(member)
        observed = f'reset_{seed}_frame_0000'
        ordered.append(dict(cohort=cohort, reset_seed=seed, observation_id=observed, member=member['name']))
        rows.append(dict(order=index, cohort=cohort, reset_seed=seed, observation_id=observed, configuration=configuration,
            role=scoped.RECONSTRUCTION_ROLE, original_native_state='UNKNOWN',
            source_pin=dict(run_id=scoped.CAPTURE_RUN, archive_sha256=scoped.CAPTURE_ARCHIVE_SHA256,
                member=member['name'], member_sha256=member['sha256'], member_bytes=member['bytes'])))
    capture = dict(run_id=scoped.CAPTURE_RUN, context=p.CONTEXT, ordered_rows=ordered,
        compute=dict(kernel_id=145145744, version=18, provider_status='COMPLETE'),
        archive=dict(sha256=scoped.CAPTURE_ARCHIVE_SHA256, files=members))
    payload = dict(schema='ab-a-next-capture-conditional-configurations-v1', run_id=scoped.EXTRACTION_RUN,
        scope_id=scoped.SCOPE_ID, context=p.CONTEXT, role=scoped.RECONSTRUCTION_ROLE, rows=rows,
        historical_physical_states_admitted=False, physical_exclusions_admitted=False,
        preserved_UNKNOWN_ids=list(scoped.ACT_UNKNOWN_IDS), original_native_state='UNKNOWN')
    evidence = dict(source_id='CAPTURE_FIXTURE', selector='$')
    authenticated = dict(evidence, kind=scoped.RECONSTRUCTION_KIND, record_sha256=p.canonical_sha256(payload))
    auth.index.append(authenticated)
    pin = dict(name=scoped.CONFIGURATIONS_NAME, bytes=100, sha256='a'*64)

    def check(reset):
        return scoped.evaluate_candidate(catalog, reset, dict(record=payload, evidence=evidence), auth.sources, auth.index,
                                         reconstruction_pin=pin, capture_source=capture)

    with patch.object(scoped, 'CATALOG_SHA256', catalog['catalog_sha256']):
        collision = check(candidate(auth))
        assert collision['status'] == 'REJECTED_GEOMETRY_COLLISION'
        assert len(collision['conditional_reconstruction_collisions']) == 50
        assert collision['direct_native_collisions'] == []
        direct = check(candidate(auth, raw=fields(.25)))
        assert len(direct['direct_native_collisions']) == 1 and direct['conditional_reconstruction_collisions'] == []
        clear = check(candidate(auth, raw=fields(.31)))
        assert clear['status'] == 'SCOPED_TECHNICAL_PRECHECK_CLEAR_NOT_ADMITTED' and not clear['admitted']
        assert clear['preserved_UNKNOWN_ids'] == list(scoped.ACT_UNKNOWN_IDS)
        assert clear['unresolved_registered_exposures'][0]['scope'] == 'SYNTHETIC_UNRESOLVED'
        assert check(candidate(auth, seed=15))['status'] == 'REJECTED_NUMERIC_RESERVATION'
        rows.reverse()
        authenticated['record_sha256'] = p.canonical_sha256(payload)
        with expect_error(ValueError, match='manifest order'):
            check(candidate(auth))


def test_alias_and_clock_changes_are_not_geometric_novelty():
    auth,catalog=setup_catalog(actual=[reference(original='b'*64)])
    assert len(catalog['alias_differences'])==1
    raw=fields();raw['time']=900.;raw['wrapper_step']=22
    assert digest(raw)!=catalog['actual'][0]['native_vector_sha256']
    assert evaluate(auth,catalog,candidate(auth,raw=raw))['status']=='REJECTED_GEOMETRY_COLLISION'


@cases('change',['antipodal','position_near','rotation_near','robot_near'])
def test_tolerant_geometry_collisions(change):
    auth,catalog=setup_catalog();raw=fields()
    if change=='antipodal':raw['qpos'][9:13]=[-1.,0.,0.,0.]
    if change=='position_near':raw['qpos'][6]+=5e-7
    if change=='rotation_near':raw['qpos'][9:13]=[float(np.cos(2e-7)),0.,0.,float(np.sin(2e-7))]
    if change=='robot_near':raw['qpos'][0]+=5e-10
    assert evaluate(auth,catalog,candidate(auth,raw=raw))['status']=='REJECTED_GEOMETRY_COLLISION'


def test_reserved_seed_rejected_despite_novel_hash():
    auth,catalog=setup_catalog()
    assert evaluate(auth,catalog,candidate(auth,seed=15))['status']=='REJECTED_NUMERIC_RESERVATION'


def test_unresolved_context_and_coverage_fail_closed():
    auth,catalog=setup_catalog(unresolved=p.CURRENT_DECLARED_GAPS)
    result=evaluate(auth,catalog,candidate(auth),stage='FINAL')
    assert result['status']=='PENDING_DECLARED_SCOPE_COVERAGE' and not result['admitted']
    context=dict(p.CONTEXT,condition='target_x_p030')
    assert evaluate(auth,catalog,candidate(auth,context=context))['status']=='PENDING_UNKNOWN_CONTEXT'


def test_virtual_overlap_keeps_roles_and_collision():
    configuration={k:fields()[k] for k in p.CONFIG}
    virtual=[dict(pool_id=pool,reset_seed=10,configuration=configuration,context=p.CONTEXT,
        provenance=dict(source_ids=['SYNTHETIC_ONLY'])) for pool in ['pool-1','pool-2']]
    auth,catalog=setup_catalog(virtual=virtual)
    assert catalog['actual_count']==1 and catalog['potential_configuration_count']==2
    assert evaluate(auth,catalog,candidate(auth,raw=fields()))['status']=='REJECTED_GEOMETRY_COLLISION'


@cases('fault',['boolseed','shape','nonfinite','boolfield','zeroquaternion','outcome','digest','missing_native'])
def test_malformed_or_outcome_candidate_refused(fault):
    auth,catalog=setup_catalog();row=candidate(auth)['record']
    if fault=='boolseed':row['reset_seed']=True
    if fault=='shape':row['native_fields']['qpos']=[0.]
    if fault=='nonfinite':
        # JSON evidence cannot bind nonfinite values at all.
        row['native_fields']['qpos'][0]=float('nan')
    if fault=='boolfield':row['native_fields']['qpos']=[True]*13
    if fault=='zeroquaternion':row['native_fields']['qpos'][9:13]=[0.]*4
    if fault=='outcome':row['success']=True
    if fault=='digest':row['native_vector_sha256']='c'*64
    if fault=='missing_native':del row['native_fields']
    with expect_error(ValueError):
        wrapped=auth.bind(row,'ACTUAL_NATIVE_CANDIDATE')
        evaluate(auth,catalog,wrapped)


def test_reference_duplicates_missing_or_forged_evidence_refused():
    with expect_error(ValueError,match='Duplicate actual'):
        setup_catalog(actual=[reference(),reference()])
    bad=reference();bad['configuration_matches']=False
    with expect_error(ValueError,match='acceptance missing'):
        setup_catalog(actual=[bad])
    auth,catalog=setup_catalog();row=candidate(auth)
    row['evidence']['selector']='$.not-authenticated'
    with expect_error(ValueError,match='not in caller-authenticated'):
        evaluate(auth,catalog,row)


def test_positive_final_only_in_synthetic_fully_covered_frozen_fixture():
    auth,catalog=setup_catalog();row=candidate(auth)
    assert evaluate(auth,catalog,row)['status']=='DRAFT_PRECHECK_CLEAR_NOT_ADMITTED'
    assert not evaluate(auth,catalog,row)['admitted']
    assert evaluate(auth,catalog,row,stage='FINAL')['status']=='PENDING_FROZEN_PLAN'
    record=dict(schema='ab-a-next-immutable-admission-plan-v1',status='FROZEN',scope_id='SYNTHETIC_FULL_SCOPE',context=p.CONTEXT,
        catalog_sha256=catalog['catalog_sha256'],roots=[dict(id='synthetic-new',reset_seed=99)],order=['synthetic-new'],
        budget=dict(max_native_calls=1,max_controls=12,max_active_seconds=2.),no_outcome_replacement=True)
    plan=auth.bind(record,'FROZEN_SCIENTIFIC_PLAN')
    result=evaluate(auth,catalog,row,stage='FINAL',frozen_plan=plan)
    assert result['admitted'] and result['status']=='FINAL_ADMITTED_DECLARED_SCOPE_ONLY'
    assert catalog['inputs_pinned'] is False and catalog['formal_roots_chosen'] is False
    changed=copy.deepcopy(record);changed['budget']['max_active_seconds']=float('inf')
    with expect_error(ValueError):auth.bind(changed,'FROZEN_SCIENTIFIC_PLAN')


def test_plan_rebinding_and_incomplete_scope_rejected():
    auth,catalog=setup_catalog();row=candidate(auth)
    catalog['actual_count']=3
    with expect_error(ValueError,match='Catalog identity'):
        evaluate(auth,catalog,row)


def test_self_rehash_cannot_rebind_unauthenticated_catalog():
    auth,catalog=setup_catalog(unresolved=p.CURRENT_DECLARED_GAPS)
    row=candidate(auth);catalog['coverage']['unresolved']=[]
    body={k:v for k,v in catalog.items() if k!='catalog_sha256'}
    catalog['catalog_sha256']=p.canonical_sha256(body)
    with expect_error(ValueError,match='caller-authenticated source binding'):
        evaluate(auth,catalog,row,stage='FINAL')


def test_virtual_unknown_context_rejected():
    raw=dict(pool_id='unsupported',reset_seed=12,configuration={k:fields()[k] for k in p.CONFIG},
        context=dict(p.CONTEXT,library_sha256='d'*64),provenance=dict(source_ids=['SYNTHETIC_ONLY']))
    with expect_error(ValueError,match='Unsupported virtual'):
        setup_catalog(virtual=[raw])


def load_tests(loader,tests,pattern):
    suite=unittest.TestSuite()
    for name,function in list(globals().items()):
        if not name.startswith('test_') or not callable(function):continue
        variants=getattr(function,'parameter_cases',None)
        if variants is None:suite.addTest(unittest.FunctionTestCase(function,description=name))
        else:
            parameter,values=variants
            for value in values:
                def run(function=function,parameter=parameter,value=value):function(**{parameter:value})
                suite.addTest(unittest.FunctionTestCase(run,description=name+'['+str(value)+']'))
    return suite


if __name__=='__main__':unittest.main()
