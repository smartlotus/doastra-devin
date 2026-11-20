"""Single originally unopened root; never pools an earlier success/UNKNOWN."""
from research.matched_labeler_science.rules import CutSelector,live_path_take

ROOTS=(2036102011,)


def registered_prefixes():
    return [dict(key='2036102011|'+name,root=2036102011,
        condition=dict(id=name,kind=kind,delta=delta)) for name,kind,delta in
        [('home','home',[0.,0.]),('target_x_p030','target',[.03,0.])]]


def final_exit(prefix_count,cut_count,branches,technical_error=False):
    if technical_error:return 'INCOMPLETE'
    if prefix_count!=2:return 'INCOMPLETE'
    if cut_count==0 and not branches:return 'SCOPE_NOT_OBSERVED'
    if cut_count!=1 or len(branches)!=2 or not all(row.get('valid') for row in branches):return 'INCOMPLETE'
    paired={row['controller']:row['success'] for row in branches}
    if set(paired)!={'teacher','primitive'}:return 'INCOMPLETE'
    if paired['primitive'] and not paired['teacher']:return 'SINGLE_STATE_RESCUE_WITNESS'
    if paired['primitive'] and paired['teacher']:return 'SINGLE_STATE_FEASIBLE_NO_REPLACEMENT_GAIN'
    return 'NO_RESCUE_WITNESS_AT_THIS_STATE'
