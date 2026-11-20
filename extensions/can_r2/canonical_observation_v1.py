"""Passive observation ledger for a separately authorized legacy-order canonical run.

No simulator imports, resets, forwards, physical steps or independent sensor calls.
Native state_reader / boundary_reader supplied by the scientific worker must be
frozen direct-array observers. Wrappers are removed before returning or raising.
"""
from collections import OrderedDict
import hashlib,json,types
import numpy as np

CALLBACKS=('_sensor','_corrupter','_filter','_delayer')
def copy_value(value):
    if isinstance(value,np.ndarray):return value.copy()
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,dict):return {k:copy_value(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [copy_value(v) for v in value]
    if value is None or type(value) in (int,float,bool,str):return value
    raise TypeError('Unregistered observation payload type')
def json_value(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,dict):return {k:json_value(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [json_value(v) for v in value]
    return value

def order_digest(order):
    return hashlib.sha256(json.dumps(list(order),separators=(',',':')).encode()).hexdigest()

class ObservationLedger:
    def __init__(self,env,configuration,emit,state_reader,boundary_reader,logging=True):
        self.env=env;self.configuration=configuration;self.emit=emit
        self.state_reader=state_reader;self.boundary_reader=boundary_reader;self.logging=logging
        self.original_update=env._update_observables
        self.instance_override=vars(env).get('_update_observables');self.had_override='_update_observables' in vars(env)
        self.original_mapping=env._observables
        actual=list(env._observables)
        if actual!=configuration['original_order']:raise ValueError('Native construction order differs from frozen source route')
        if set(actual)!=set(configuration['order']) or len(set(actual))!=26:raise ValueError('Exact26-name inventory required')
        for name,o in env._observables.items():
            spec=configuration['inventory'][name]
            if (o._enabled,o._active,list(o._data_shape))!=(spec['_enabled'],spec['_active'],spec['_data_shape']):
                raise ValueError('Observable flags/shape differ: '+name)
        self.order=list(configuration['order']);self.order_sha256=order_digest(self.order)
        self.env._observables=OrderedDict((n,self.original_mapping[n]) for n in self.order)
        self.references={n:{a:getattr(o,a) for a in CALLBACKS} for n,o in self.env._observables.items()}
        self.generation=None;self.update_number=0;self.sample_number=0;self.provenance={};self.active=False
        def observed_update(bound,force=False):return self.update(force)
        env._update_observables=types.MethodType(observed_update,env)
    def identities_restored(self):
        return all(getattr(self.env._observables[n],a) is fn for n,refs in self.references.items() for a,fn in refs.items())
    def close(self):
        if not self.identities_restored():raise RuntimeError('Cannot close with wrapped scientific callbacks')
        if self.had_override:self.env._update_observables=self.instance_override
        else:delattr(self.env,'_update_observables')
        # Candidate scientific ordering intentionally persists; never revert only
        # initialization to a different subsequent update order.
    def initialize_after_existing_reset(self,label):
        if self.active or not self.identities_restored():raise RuntimeError('Observer boundary not clean')
        if self.env._obs_cache:raise ValueError('Existing reset must supply empty cache')
        if any(o._time_since_last_sample!=0 or np.any(o._current_observed_value) for o in self.env._observables.values()):
            raise ValueError('Existing one reset not established; observer will not add a reset')
        self.generation=label;self.provenance={}
        before=float(self.env.sim.data.time)
        result=self.env._get_observations(force_update=True)
        if float(self.env.sim.data.time)!=before:raise ValueError('Sampling changed physics clock')
        if any(o._time_since_last_sample!=(.002 if o._enabled else 0.) for o in self.env._observables.values()):
            raise ValueError('Declared forced scheduling phase differs')
        if not self.identities_restored():raise RuntimeError('Callbacks not restored before fingerprint')
        return result
    def update(self,force=False):
        if self.active or not self.identities_restored():raise RuntimeError('Nested/changed observation callbacks')
        if list(self.env._observables)!=self.order:raise ValueError('Update order changed')
        if not self.logging:return self.original_update(force=force)
        self.active=True;self.update_number+=1;events=[];error=None
        try:
            for name,o in self.env._observables.items():
                for attr in CALLBACKS:
                    original=self.references[name][attr]
                    def wrapped(*args,name=name,attr=attr,original=original):
                        record=dict(kind=attr,name=name,physics_time=float(self.env.sim.data.time))
                        if attr=='_sensor':
                            record.update(cache_before=copy_value(args[0]),arrays_read_boundary=copy_value(self.state_reader(name)),existing_native_boundary=copy_value(self.boundary_reader()))
                            required=self.configuration['dependencies'].get(name,[])
                            record['missing_dependencies']=[n for n in required if n not in args[0]]
                        value=original(*args)
                        record['value']=copy_value(value)
                        if attr=='_sensor':
                            self.sample_number+=1;record['sample_id']=self.sample_number
                            record['cache_after_callback']=copy_value(args[0])
                            # Own cache assignment occurs immediately after this
                            # callback returns within the original update method.
                            affected=[name]+[n for n in args[0] if n not in record['cache_before'] or not np.array_equal(np.asarray(args[0][n]),np.asarray(record['cache_before'][n]))]
                            for key in affected:self.provenance[key]=dict(sample_id=self.sample_number,physics_time=record['physics_time'],producer=name)
                        events.append(record);return value
                    if attr=='_sensor':wrapped.__modality__=original.__modality__
                    setattr(o,attr,wrapped) # Deliberately not a validating setter.
            return self.original_update(force=force)
        except BaseException as exc:error=type(exc).__name__;raise
        finally:
            for name,o in self.env._observables.items():
                for attr,original in self.references[name].items():setattr(o,attr,original)
            self.active=False
            if not self.identities_restored():raise RuntimeError('Scientific callback identity restoration failed')
            now=float(self.env.sim.data.time)
            records={n:dict(sample=self.provenance.get(n),physical_age=None if n not in self.provenance else now-self.provenance[n]['physics_time']) for n in self.env._obs_cache}
            payload=dict(generation=self.generation,update=self.update_number,force=bool(force),physics_time=now,order_sha256=self.order_sha256,events=events,cache=copy_value(self.env._obs_cache),cache_samples=records,scheduling={n:dict(timer=o._time_since_last_sample,sampled=o._sampled,delay=o._current_delay) for n,o in self.env._observables.items()},error_type=error,scientific_callbacks_restored=True,derived_arrays_freshness='Recorded existing forward/step boundary, not inferred from sim.time')
            self.emit(json_value(payload))
            if error is None:
                sensors=[e for e in events if e['kind']=='_sensor']
                if force and ([e['name'] for e in sensors]!=[n for n in self.order if self.env._observables[n]._enabled] or len(sensors)!=14):raise ValueError('Forced pass did not invoke exact14 ordered enabled sensors once')
                if any(e['missing_dependencies'] for e in sensors):raise ValueError('Actual sampled dependency absent; original outputs retained')
