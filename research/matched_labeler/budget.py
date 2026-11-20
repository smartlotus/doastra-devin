"""Single-owner precharged budget; engineering consumes the parent proposal."""
from pathlib import Path
import json
import os
import time

ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / 'plans/20261020_matched_labeler_qualification_v2'
RUN = ROOT / 'runs/matched_labeler_qualification_20261020_v2'
REPORT = ROOT / 'reports/20261020_matched_labeler_qualification_v1'

TOTAL_CAPS = dict(live_controls=2092, live_physics=104600, trial_controls=164748,
                  trial_physics=8237400, generations=310, denoising_steps=31000,
                  renders=5000, environment_constructors=2, resets=6, packet_restores=8)
QUALIFICATION_CAPS = dict(live_controls=12, live_physics=600, trial_controls=12, trial_physics=600,
    generations=2, denoising_steps=200, renders=64, environment_constructors=2,
    model_constructors=2, data_constructors=2, renderer_constructors=2, resets=2,
    explicit_forward=4, teacher_loads=1, action_calls=13, cnn_forwards=2, unet_forwards=200,
    packet_restores=4, packet_captures=4, native_copies=2, native_data_decodes=4,
    constructor_cnn_shape_forwards=1, torch_randn_calls=202, scheduler_set_timesteps=2, processor_forward_calls=26,
    scene_updates=64, optimizer_updates=0)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value, replace=False):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    if replace:
        temp = path.with_suffix(path.suffix + '.tmp')
        with temp.open('w', encoding='utf8') as stream:
            json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    else:
        with path.open('x', encoding='utf8') as stream:
            json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)


class Budget:
    def __init__(self, run, contract, clock=time.monotonic):
        self.run, self.contract, self.clock = Path(run), contract, clock
        self.started = clock()
        self.actual = {name: 0 for name in contract['qualification_caps']}
        self.events = []
        self.stage = 'initialization'

    def tick(self):
        if self.clock() - self.started >= self.contract['qualification_wall_s']:
            raise RuntimeError('Qualification wall cap exhausted; no replay')
        if (ROOT / 'STOP').exists() or (self.run / 'STOP').exists():
            raise InterruptedError('STOP: this one-shot qualification closes incomplete without replay')
        size = sum(p.stat().st_size for p in self.run.rglob('*') if p.is_file())
        if size > self.contract['output_cap_bytes']:
            raise RuntimeError('Output cap exhausted')

    def charge(self, name, count=1):
        self.tick()
        if type(count) is not int or count < 0 or name not in self.actual:
            raise ValueError('Invalid budget reservation')
        if self.actual[name] + count > self.contract['qualification_caps'][name]:
            raise RuntimeError('Qualification call cap: ' + name)
        self.actual[name] += count
        self.events.append(dict(ordinal=len(self.events), stage=self.stage, counter=name,
                                amount=count, elapsed_s=self.clock()-self.started))
        self.persist('RUNNING')

    def persist(self, state):
        used = self.actual
        remaining = {name: limit-used.get(name, 0) for name, limit in self.contract['parent_caps'].items()}
        write(self.run / 'BUDGET.json', dict(status=state, contract_digest=self.contract['digest'],
            stage=self.stage, actual=used, qualification_wall_s=self.clock()-self.started,
            parent_total_wall_s=4200, parent_wall_s_remaining=3600,
            qualification_parent_time_reservation_s=600,
            parent_time_semantics='Conservatively reserve the full600s including source checks/preparation/audit; do not reset or refund this reservation during this qualification',
            parent_remaining=remaining, qualification_cap_s=600,
            counter_semantics='Reserved before Python API call; incomplete calls remain charged. No scientific prefixes executed by this worker.'), True)
