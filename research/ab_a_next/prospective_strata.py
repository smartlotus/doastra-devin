"""Outcome-independent A2 time/age design,not input or resource admission."""
import hashlib

ARMS=('COMPLETE_OLD_TAIL','COMPLETE_NEW_PREFIX','NEW_FIRST_ACTION_ONLY','NOOP_OR_PREVIOUS_ACTION')
EPOCHS=(24,120)
AGES=(1,2,3,5)
SALT='AB_A_A2_PROSPECTIVE_TIME_AGE_001'


def assign(root_ids):
    """Generate exact schedules only after a separate root-admission stage.

    The argument contains IDs only,so outcome/loss/contact fields cannot affect
    assignment. Whole32-root blocks balance all8strata andarm positions.
    Root count androot identities are not chosen by this module.
    """
    if not root_ids or any(not isinstance(s,str) or not s for s in root_ids):raise ValueError('Nonempty explicit string root IDs required')
    if len(set(root_ids))!=len(root_ids) or len(root_ids)%32:raise ValueError('Unique roots in complete32-root design blocks required')
    ordered=sorted(root_ids,key=lambda name:(hashlib.sha256((SALT+'|'+name).encode()).hexdigest(),name))
    strata=[(epoch,age) for epoch in EPOCHS for age in AGES];rows=[]
    for rank,root in enumerate(ordered):
        stratum=rank%8;replicate=rank//8;epoch,age=strata[stratum]
        rotation=replicate%4;arms=list(ARMS[rotation:]+ARMS[:rotation])
        rows.append(dict(root_id=root,order=rank,nominal_time_epoch=epoch,old_age=age,remaining=6-age,
            cut_control=epoch+age,parent_last_query_control=epoch,parent_query_interval=6,
            intervention_query_controls='cut_control+6*k',primary_eligible=age<=3,
            head_order=[6101,6102] if replicate%2==0 else [6102,6101],branch_order=arms,
            m1_diagnostic_only=(age==5)))
    return rows


def rules():
    return dict(schema='ab-a-next-prospective-time-age-rules-v1',status='DESIGN_RULES_NOT_A_FROZEN_SCIENTIFIC_RUN',
        time_epochs=list(EPOCHS),old_ages=list(AGES),strata=8,complete_balancing_block_roots=32,
        exact_cut_controls=[e+a for e in EPOCHS for a in AGES],
        phase_semantics='Nominal elapsed-control strata,not claimed contact/approach/task-progress phases',
        selection='One time/age stratum per physical root,shared by both fixed heads;no outcome-triggered cuts orreplacement',
        primary_eligible_ages=[1,2,3],diagnostic_only_ages=[5],hash_order_salt=SALT,
        maximum_primary_root_fraction=.75,
        power_interpretation='Earlier sensitivity counts primary independent roots,not total roots;this design has atmost24primary roots per32planned beforeparent/initial exclusions',
        parent_success='Unavailable cut retained as PARENT_SUCCESS with no replacement;doesnot become failure',
        arm_order='Four cyclic orders,balanced across positions in each time/age stratum percomplete32-root block',
        head_order='Two fixed heads alternate first position within each time/age stratum',
        fourth_arm='Retain only if holding prior absoluteXY is natively qualified before scientific freeze;never change arms after outcomes',
        analysis=dict(unit='Physical root',heads='Equally weighted fixed head estimates within root,never two independent samples',
            primary='CompleteNewPrefix minusCompleteOldTail onremaining>=3',
            mechanism='CompleteNewPrefix minusNewFirstActionOnly',
            weights='Equal prespecified weights for six primary time/age strata andtwo fixed heads',
            eligibility='Remaining>=3 andboth frozen heads havevalid sharedparent cuts;availability is checked before branch intervention. Parent-success/initial-invalid roots retained outside this conditional estimand,with no replacement',
            outcome_semantics='Full native task success=1;qualified valid-policy timeout/refusal without prior success=0,with separate disposition;technical UNKNOWN is never 0',
            missing='Keep every preeligible root in the denominator. Unknown pairedY gives an interval in[-1,1],not deletion;propagate withinroot equalhead weights beforefixedstratum weights',
            uncertainty='Root-cluster inference onlower/upper identification bounds;point estimate only ifidentified. Prespecify final bootstrap/budget details before scientific freeze'),
        new_root_count=None,reset_seeds=None,query_rng_seeds=None,predictor_split=None,
        cost_budget=None,inputs_pinned=False,execution_enabled=False,automatic_replay=False,
        next='Measure native full-prefix qualification andcomplete root/physical admission before choosing rootcount,finitecostcaps andfinal missingness/predictor rules')


def root_success_bounds(per_head):
    """Equal fixed-head contrast;technical unknown remains anidentified interval.

    Eligibility/disposition are determined by the caller before intervention.
    This function cannot turn unavailable cuts into branch outcome labels.
    """
    if set(per_head)!={'6101','6102'}:raise ValueError('Both fixed heads required;do not count heads as independent roots')
    lower=upper=0.
    for pair in per_head.values():
        if set(pair)!={'COMPLETE_NEW_PREFIX','COMPLETE_OLD_TAIL'}:raise ValueError('Exact primary paired outcomes required')
        new,old=pair['COMPLETE_NEW_PREFIX'],pair['COMPLETE_OLD_TAIL']
        if any(value is not None and (type(value)is not int or value not in (0,1)) for value in (new,old)):
            raise ValueError('Native binaryY or explicit unknownNone required')
        lower+=((0 if new is None else new)-(1 if old is None else old))/2
        upper+=((1 if new is None else new)-(0 if old is None else old))/2
    return dict(lower=lower,upper=upper,point=lower if lower==upper else None,independent_root_count=1)
