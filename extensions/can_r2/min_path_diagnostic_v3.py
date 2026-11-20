"""Record an unqualified pre-reset buffer observation, never a reset signature."""
import types
import numpy as np


def diagnostic_values(value,references=None,path='',exceptions=None):
    """Only the known DeltaBuffer(None) observation gets a typed description.

    Canonical fingerprint(value) remains unchanged and rejects object arrays.
    This does not write robot/controller state or invoke native operations.
    """
    references=references or {};exceptions=exceptions if exceptions is not None else []
    if any(value is ref for ref in references.values()):return value
    if isinstance(value,np.ndarray) and value.dtype.hasobject:
        if path!='/buffers/recent_torques/fields/current' or value.shape!=() or value.item() is not None:
            raise ValueError('Unregistered diagnostic object array at '+path)
        record=dict(path=path,dtype=value.dtype.str,shape=[],scalar_type='NoneType',value=None,
                    diagnostic_only=True,canonical_qualification=False)
        exceptions.append(record)
        return dict(unqualified_object_array_observation=record)
    if type(value).__module__=='robosuite.utils.buffers':
        return dict(diagnostic_buffer_class=type(value).__name__,
                    fields=diagnostic_values(vars(value),references,path+'/fields',exceptions))
    if isinstance(value,dict):
        return {key:diagnostic_values(item,references,path+'/'+str(key),exceptions) for key,item in value.items()}
    if isinstance(value,(tuple,list)):
        return [diagnostic_values(item,references,path+'/'+str(i),exceptions) for i,item in enumerate(value)]
    # Functions/references/numeric arrays retain the original strict observer's
    # source checks. No arbitrary object repr/pickle or implicit trust is added.
    return value
