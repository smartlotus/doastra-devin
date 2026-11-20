"""Synthetic six-control treatment protocol; no policy or native execution.

The old-tail arm uses the cut-time new suffix as fixed fill. Consequently this
is a treatment-protocol comparison, not pure equal-length plan-content causality.
Cursor persistence is caller-owned; a cursor is not a simulator recovery state.
"""
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import re


COMPLETE_OLD_TAIL = 'COMPLETE_OLD_TAIL'
COMPLETE_NEW_PREFIX = 'COMPLETE_NEW_PREFIX'
NEW_FIRST_ACTION_ONLY = 'NEW_FIRST_ACTION_ONLY'
NOOP_OR_PREVIOUS_ACTION = 'NOOP_OR_PREVIOUS_ACTION'
ARMS = frozenset({COMPLETE_OLD_TAIL, COMPLETE_NEW_PREFIX, NEW_FIRST_ACTION_ONLY, NOOP_OR_PREVIOUS_ACTION})
BOUNDS = ((.075, -.17), (.39, .17))


class ProtocolError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise ProtocolError(message)


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def xy(value):
    require(type(value) is tuple and len(value) == 2 and
            all(type(item) in (int, float) and math.isfinite(item) for item in value), 'Immutable finite XY required')


def name(value):
    require(isinstance(value, str) and re.fullmatch(r'[A-Za-z0-9_-]{1,160}', value), 'Explicit source/plan/run identity required')


def plan_name(value):
    require(isinstance(value, str) and re.fullmatch(r'[A-Za-z0-9_:-]{1,160}', value),
            'Bounded safe ASCII plan identity required')


@dataclass(frozen=True, slots=True)
class Plan:
    plan_id: str
    source_id: str
    queried_at: int
    available_at: int
    actions: tuple

    def __post_init__(self):
        plan_name(self.plan_id); name(self.source_id)
        require(type(self.queried_at) is int and self.queried_at >= 0 and
                type(self.available_at) is int and self.available_at == self.queried_at,
                'Synchronous plan query/arrival identity differs')
        require(type(self.actions) is tuple and len(self.actions) == 6, 'Exactly six immutable original lanes required')
        for action in self.actions:
            xy(action)


@dataclass(frozen=True, slots=True)
class PreviousAction:
    source_id: str
    control: int
    action: tuple

    def __post_init__(self):
        name(self.source_id)
        require(type(self.control) is int and self.control >= 0, 'Previous control required')
        xy(self.action)


@dataclass(frozen=True, slots=True)
class Entry:
    control: int
    offset: int
    action: tuple
    origin: str
    source_id: str
    plan_id: str | None
    source_lane: int | None
    queried_at: int | None
    previous_control: int | None = None


@dataclass(frozen=True, slots=True)
class Schedule:
    run_id: str
    arm: str
    cut: int
    old_age: int
    old_remaining: int
    primary_eligible: bool
    entries: tuple
    shared_post_query_rng_sha256: str
    digest: str

    @property
    def next_query_control(self):
        return self.cut+6


def build_schedule(*, run_id, expected_source_id, cut, old, new, arm,
                   shared_post_query_rng_sha256, previous=None, native_previous_action_allowed=False):
    """Build original-order lanes. Envelope legality is checked only by next_step.

    All branches bind the same post-cut-query RNG identity. This function does
    not generate, reset or verify a real RNG. Queries are forbidden inside the
    commitment [cut,cut+6); the cut proposal was paid once before branching.
    """
    name(run_id); name(expected_source_id)
    require(type(cut) is int and cut >= 1 and isinstance(old, Plan) and isinstance(new, Plan), 'Cut and immutable plans required')
    require(arm in ARMS, 'Unknown treatment arm')
    require(type(native_previous_action_allowed) is bool, 'Explicit native hold permission flag required')
    require(old.source_id == new.source_id == expected_source_id and old.plan_id != new.plan_id, 'Plan source identity differs')
    require(new.queried_at == new.available_at == cut, 'Fresh proposal must arrive at this cut')
    age = cut-old.queried_at
    require(1 <= age <= 5 and old.available_at <= cut, 'Old plan must have a legal aligned tail')
    require(isinstance(shared_post_query_rng_sha256, str) and
            re.fullmatch(r'[a-f0-9]{64}', shared_post_query_rng_sha256), 'Shared post-query RNG identity required')
    m = 6-age
    if arm == NOOP_OR_PREVIOUS_ACTION:
        require(native_previous_action_allowed and isinstance(previous, PreviousAction), 'Native previous-action hold is not admitted')
        require(previous.source_id == expected_source_id and previous.control == cut-1, 'Previous executed action identity differs')
    entries = []
    for offset in range(6):
        if arm == NOOP_OR_PREVIOUS_ACTION:
            entry = Entry(cut+offset, offset, previous.action, 'previous', previous.source_id,
                          None, None, None, previous.control)
        else:
            use_old = offset < m and (arm == COMPLETE_OLD_TAIL or (arm == NEW_FIRST_ACTION_ONLY and offset > 0))
            plan, lane, origin = (old, age+offset, 'old') if use_old else (new, offset, 'new')
            entry = Entry(cut+offset, offset, plan.actions[lane], origin, plan.source_id, plan.plan_id, lane, plan.queried_at)
        entries.append(entry)
    data = dict(run_id=run_id, arm=arm, cut=cut, old_age=age, old_remaining=m,
                primary_eligible=m >= 3, entries=tuple(entries), shared_post_query_rng_sha256=shared_post_query_rng_sha256)
    digest = identity({key: [asdict(x) for x in value] if key=='entries' else value for key, value in data.items()})
    return Schedule(**data, digest=digest)


def query_due(schedule, absolute_control):
    """Fixed opportunities cut+6k; no relative-clock reset at an arm's tail end."""
    require(type(absolute_control) is int and absolute_control >= schedule.cut, 'Absolute control before cut')
    return (absolute_control-schedule.cut) % 6 == 0


@dataclass(frozen=True, slots=True)
class Cursor:
    run_id: str
    schedule_digest: str
    next_offset: int = 0
    status: str = 'ACTIVE'

    def to_dict(self):
        return dict(schema='ab-a-next-sequence-cursor-v1', **asdict(self))


def validate_cursor(schedule, cursor):
    require(isinstance(schedule, Schedule) and type(schedule.entries) is tuple and len(schedule.entries) == 6,
            'Six-entry immutable schedule required')
    payload = asdict(schedule)
    payload.pop('digest')
    require(identity(payload) == schedule.digest, 'Schedule content digest differs')
    require(isinstance(cursor, Cursor) and cursor.run_id == schedule.run_id and
            cursor.schedule_digest == schedule.digest, 'Cursor schedule identity differs')
    require(type(cursor.next_offset) is int and 0 <= cursor.next_offset <= 6 and
            cursor.status in {'ACTIVE', 'PAUSED', 'REFUSED', 'COMPLETE'}, 'Invalid cursor state')
    require((cursor.status == 'COMPLETE') == (cursor.next_offset == 6), 'Cursor completion differs')


def restore_cursor(schedule, value):
    require(type(value) is dict and set(value) == {'schema', 'run_id', 'schedule_digest', 'next_offset', 'status'}
            and value['schema'] == 'ab-a-next-sequence-cursor-v1', 'Invalid serialized cursor')
    cursor = Cursor(**{key: value[key] for key in ('run_id', 'schedule_digest', 'next_offset', 'status')})
    validate_cursor(schedule, cursor)
    return cursor


def start(schedule):
    return Cursor(schedule.run_id, schedule.digest)


def resume(schedule, cursor):
    validate_cursor(schedule, cursor)
    require(cursor.status == 'PAUSED', 'Only a scoped paused cursor can resume')
    return Cursor(cursor.run_id, cursor.schedule_digest, cursor.next_offset)


def next_step(schedule, cursor, *, stop_run_id=None):
    """Return (entry, cursor, disposition) without committing any control.

    A scoped STOP is checked before each next action. Unrelated STOP is ignored.
    REFUSED retains the unexecuted offset; there is no clipping or fallback.
    """
    validate_cursor(schedule, cursor)
    if cursor.status != 'ACTIVE':
        return None, cursor, cursor.status
    if stop_run_id == schedule.run_id:
        return None, Cursor(cursor.run_id, cursor.schedule_digest, cursor.next_offset, 'PAUSED'), 'PAUSED'
    entry = schedule.entries[cursor.next_offset]
    legal = all(BOUNDS[0][axis] <= entry.action[axis] <= BOUNDS[1][axis] for axis in (0, 1))
    if not legal:
        return None, Cursor(cursor.run_id, cursor.schedule_digest, cursor.next_offset, 'REFUSED'), 'ENVELOPE_REFUSAL'
    return entry, cursor, 'READY'


def commit(schedule, cursor, entry):
    """Acknowledge exactly the current prepared action after caller execution.

    Caller must persist the returned cursor once per acknowledged action. This
    stateless helper cannot detect replay of an obsolete cursor or restore native
    state; it never claims cross-process exactly-once physical execution.
    """
    ready, _, status = next_step(schedule, cursor)
    require(status == 'READY' and entry == ready, 'Commit is not the next legal scheduled action')
    offset = cursor.next_offset+1
    return Cursor(cursor.run_id, cursor.schedule_digest, offset, 'COMPLETE' if offset == 6 else 'ACTIVE')
