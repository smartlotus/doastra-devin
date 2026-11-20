"""Offline proposal for a NEW worker revision; never patches frozen hold006."""
from dataclasses import asdict


def python_value(value):
    """Normalize nested NumPy scalars without coercing strings or booleans."""
    if isinstance(value, (list, tuple)):
        return [python_value(item) for item in value]
    if hasattr(value, 'tolist'):
        return python_value(value.tolist())
    return value


def diagnostic(history, spec, predicates, fields):
    arrays = {key: [python_value(value) for value in history[key]]
              for key in (*fields, 'time')}
    value = predicates(arrays, len(history['time']) - 1, asdict(spec))
    if value['status'] != 'VALID':
        raise ValueError('PREDICATE_UNKNOWN:' + value['reason'])
    return value
