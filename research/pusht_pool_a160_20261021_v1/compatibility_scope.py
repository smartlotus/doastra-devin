"""Measured public MuJoCo call boundary during saved-state rendering only."""


class MeasuredScope:
    forbidden = ('mj_step', 'mj_step1', 'mj_step2', 'mj_resetData', 'mj_resetDataKeyframe')
    positive = ('mj_setState', 'mj_forward')

    def __init__(self, module):
        self.module = module
        self.original = {}
        self.counts = dict.fromkeys(self.forbidden+self.positive, 0)

    def __enter__(self):
        for name in self.counts:
            original = getattr(self.module, name)
            self.original[name] = original
            def measured(*args, _name=name, _original=original, **kwargs):
                self.counts[_name] += 1
                if _name in self.forbidden:
                    raise ValueError('Forbidden physics/reset in saved-state rendering: '+_name)
                return _original(*args, **kwargs)
            setattr(self.module, name, measured)
        return self

    def __exit__(self, *_):
        for name, original in self.original.items():
            setattr(self.module, name, original)
