"""Proposed successor rule; never used to reclassify original052 acceptance.

All primary fields and other derived fields remain exactly numerically equal.
Only two-dimensional distance is checked against an exact rational roundoff
bound for normal binary64 square/add/sqrt operations on rounded differences.
"""
from fractions import Fraction as F
import math
import sys

U=F(1,2**53)
GAMMA3=3*U/(1-3*U)

def finite(value):
    if isinstance(value,dict):return all(finite(v) for v in value.values())
    if isinstance(value,(list,tuple)):return all(finite(v) for v in value)
    if isinstance(value,float):return math.isfinite(value)
    return isinstance(value,(int,bool,str)) or value is None

def squared_bounds(block,target):
    if len(block)!=2 or len(target)!=2:raise ValueError('TWO_DIMENSIONAL_COORDINATES_REQUIRED')
    delta=[float(x)-float(y) for x,y in zip(block,target)]
    if not all(math.isfinite(x) for x in delta):raise ValueError('NONFINITE_DIFFERENCE')
    terms=[F(x)**2 for x in delta]
    minimum=F(sys.float_info.min);maximum=F(sys.float_info.max)
    if any(x and x<minimum for x in terms):raise ValueError('SUBNORMAL_PRODUCT_UNQUALIFIED')
    z=sum(terms,F(0))
    if z*(1+GAMMA3)>maximum:raise ValueError('OVERFLOW_UNQUALIFIED')
    # Two products and one addition: conservative gamma3 relative bound.
    # Correctly rounded normal square root contributes at most u relatively.
    return z*(1-GAMMA3)*(1-U)**2,z*(1+GAMMA3)*(1+U)**2

def compare(actual,expected):
    if set(actual)!=set(expected):return dict(accepted=False,reason='FIELD_SET_CHANGED')
    if not finite(actual) or not finite(expected):return dict(accepted=False,reason='NONFINITE_STATE')
    other=[k for k in expected if k!='dxy' and actual[k]!=expected[k]]
    if other:return dict(accepted=False,reason='EXACT_FIELD_DIFFERENCE',fields=other)
    try:
        low,high=squared_bounds(expected['block_xy'],expected['target_xy'])
        for state in (actual,expected):
            distance=state['dxy']
            if type(distance) not in (int,float) or distance<0 or not low<=F(distance)**2<=high:
                return dict(accepted=False,reason='DERIVED_DISTANCE_OUTSIDE_BOUND')
    except (ValueError,KeyError,TypeError,OverflowError) as e:
        return dict(accepted=False,reason=str(e))
    return dict(accepted=True,reason='PRIMARY_EXACT_DXY_BOUNDED',dxy_equal=actual['dxy']==expected['dxy'],
                scientific_scope='NEW_RULE_ONLY_NOT_ORIGINAL052_ADMISSION')
