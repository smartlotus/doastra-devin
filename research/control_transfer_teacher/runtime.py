"""Bounded attempts, durable query identity and two-slot native checkpoints."""
import hashlib
from pathlib import Path
import time
import zipfile
import numpy as np
from research.skill_recovery import common
from research.rotation_reference.runner import arrays_digest, query_data, seed_for
from research.teacher_state_effect.branch import integration
from research.control_induced_transfer import native_entry


class Paused(RuntimeError): pass
class Exhausted(RuntimeError): pass


class Ledger:
    def __init__(self, run, c, clock=time.monotonic, wall=time.time):
        self.run, self.path = Path(run), Path(run) / 'budget_ledger.json'
        self.clock, self.wall, self.last = clock, wall, clock()
        self.state = common.read_json(self.path) if self.path.exists() else dict(
            contract_digest=c['digest'], caps=c['caps'], cap_seconds=c['cap_seconds'],
            spent_seconds=0., **{k: 0 for k in c['caps']}, pending_query=None, chunk_attempts={},
            control_attempts={}, active_chunk=None, session_open=False)
        if (self.state['contract_digest'] != c['digest'] or self.state['caps'] != c['caps']
                or self.state['cap_seconds'] != c['cap_seconds']):
            raise ValueError('existing cumulative budget identity changed')
        if self.state['session_open']:
            gap = wall() - self.state['last_accounted_wall']
            if gap < 0: raise ValueError('wall clock moved backward across interrupted session')
            self.state['spent_seconds'] += gap
        self.state['session_open'] = True
        self.save()

    def save(self):
        now = self.clock()
        self.state['spent_seconds'] += max(0., now - self.last)
        self.last = now
        self.state['last_accounted_wall'] = self.wall()
        common.write_json(self.path, self.state)

    def close(self):
        self.state['session_open'] = False
        self.save()

    def boundary(self):
        self.save()
        if self.state['spent_seconds'] >= self.state['cap_seconds']:
            raise Exhausted('cumulative worker time exhausted')
        if (self.run / 'STOP').exists() or (common.ROOT / 'STOP').exists():
            raise Paused('STOP acknowledged at durable H6/query boundary')

    def reserve(self, name):
        if name not in self.state['caps']: raise ValueError('unknown work resource')
        if self.state[name] >= self.state['caps'][name]: raise Exhausted(name + ' cap exhausted')
        if name == 'controls':
            active = self.state['active_chunk']
            if active is None or self.state['control_attempts'][active] >= 6:
                raise ValueError('control reservation outside the fixed H6 attempt')
            self.state['control_attempts'][active] += 1
        self.state[name] += 1
        self.save()

    def begin_chunk(self, key):
        n = self.state['chunk_attempts'].get(key, 0)
        if n >= 2: raise Exhausted('two charged physical attempts for this chunk exhausted')
        self.state['chunk_attempts'][key] = n + 1
        active = key + '#' + str(n + 1)
        self.state['active_chunk'] = active
        self.state['control_attempts'][active] = 0
        self.save()

    def reconcile_query(self):
        p = self.state['pending_query']
        if p is None: return
        saved = common.episode_unit(self.run, 'queries', p['key'])
        if saved is None or saved[0] != p['row']:
            raise ValueError('unknown/uncommitted teacher output; automatic resampling refused')
        self.state['pending_query'] = None
        self.save()


def teacher_query(run, c, case, backend, window, ledger, get_teacher):
    ledger.boundary()
    step = int(backend.env.current_step)
    key = case['key'] + '|' + str(step)
    raw_input = query_data(window)
    native = integration(backend)
    from research.perception_lifecycle.probe import camera_stats
    cameras = [{n: camera_stats(frame[n], c['camera_health']) for n in ('cam_top', 'cam_side')} for frame in window]
    if not all(v['healthy'] for frame in cameras for v in frame.values()):
        raise ValueError('camera health failure is technical, not teacher failure')
    seed = seed_for(c, dict(seed=int(case['key'].split('|')[-1]), cut_step=case['cut_step']), step)
    identity = dict(contract_digest=c['digest'], case_key=case['key'], step=step, seed=seed,
        input_sha256=arrays_digest(raw_input), native_sha256=arrays_digest({'integration': native}),
        full_native_sha256=hashlib.sha256(backend.env.data.__getstate__()).hexdigest(),
        nfe=100, camera_receipts=cameras)
    ledger.reconcile_query()
    saved = common.episode_unit(run, 'queries', key)
    if saved is None:
        teacher = get_teacher()
        ledger.boundary()  # Model initialization is charged; no query started yet.
        ledger.reserve('queries')
        row = dict(identity, attempt=ledger.state['queries'])
        ledger.state['pending_query'] = dict(key=key, row=row)
        ledger.save()
        value = np.asarray(teacher.chunk(window, seed))
        if value.shape != (16, 2) or value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError('finite physical float32 raw16 teacher output required')
        scheduler = teacher.policy.diffusion.noise_scheduler
        if scheduler.__class__.__name__ != 'DDPMScheduler' or len(scheduler.timesteps) != 100:
            raise ValueError('original DDPM100 scheduler changed')
        if not np.array_equal(integration(backend), native): raise ValueError('teacher mutated simulation state')
        common.episode_unit(run, 'queries', key, row=row,
            arrays=dict(raw_input, teacher_raw_chunk=value.copy(), pre_integration=native.copy()))
        ledger.reconcile_query()
        saved = common.episode_unit(run, 'queries', key)
    row, a = saved
    if (any(row.get(n) != v for n, v in identity.items())
        or any(not np.array_equal(a[n], v) for n, v in raw_input.items())
        or not np.array_equal(a['pre_integration'], native)
        or a['teacher_raw_chunk'].shape != (16, 2) or a['teacher_raw_chunk'].dtype != np.float32
        or not np.isfinite(a['teacher_raw_chunk']).all()):
        raise ValueError('cached teacher output/input/native/seed identity changed')
    ledger.boundary()  # STOP after sampling waits for output submission.
    return key, a['teacher_raw_chunk'][1:7].copy()


def checkpoint(run, c, case, revision, packet, traces, queries):
    key = hashlib.sha256(case['key'].encode()).hexdigest() + ':' + str(revision % 2)
    row = dict(contract_digest=c['digest'], case_key=case['key'], revision=revision,
               step=packet['current_step'], query_executions=queries)
    arrays = native_entry.arrays(packet)
    arrays.update({'trace_' + n: np.asarray(v) for n, v in traces.items()})
    # Only the older slot is replaced. The preceding complete slot survives a
    # write interruption; receipt checksum rejects a partially replaced slot.
    common.episode_unit(run, 'checkpoints', key, row=row, arrays=arrays)


def load_checkpoint(run, c, case):
    good, errors = [], []
    for slot in (0, 1):
        key = hashlib.sha256(case['key'].encode()).hexdigest() + ':' + str(slot)
        try:
            unit = common.episode_unit(run, 'checkpoints', key)
            if unit is None: continue
            row, a = unit
            if row['contract_digest'] != c['digest'] or row['case_key'] != case['key']:
                raise ValueError('foreign checkpoint identity')
            packet = native_entry.from_arrays(a)
            if packet['current_step'] != row['step'] or row['revision'] % 2 != slot:
                raise ValueError('native checkpoint step/revision changed')
            if not case['cut_step'] <= row['step'] < 1000 or row['step'] % 6:
                raise ValueError('checkpoint is not a nonterminal H6 boundary')
            traces = {n[6:]: a[n] for n in a if n.startswith('trace_')}
            good.append((row, packet, traces))
        except (ValueError, OSError, KeyError, EOFError, zipfile.BadZipFile) as exc:
            errors.append(str(exc))
    if not good:
        if errors: raise ValueError('no valid checkpoint: ' + '; '.join(errors))
        return None
    return max(good, key=lambda u: u[0]['revision'])
