"""Retired segment001 launcher; retain the original whole-scope quota calculation."""
import json


def admission(quota, *, units=44, provider_seconds=2400):
    total=float(quota['total_seconds']);used=float(quota['used_seconds']);reserved=float(quota.get('reserved_seconds',0))
    available=total-used-reserved;required=units*provider_seconds
    return dict(admitted=required<=available,available_seconds=available,
                required_seconds=required,units=units,provider_seconds=provider_seconds)


def submit():
    # The frozen001 child consumes its entire provider lease before setup and
    # archival. Preserve its source as evidence, but never dispatch that route.
    raise RuntimeError('Segment001 dispatch retired: use source-bound segment003 after runtime and whole-campaign admission')


if __name__=='__main__':
    print(json.dumps(submit(),ensure_ascii=False))
