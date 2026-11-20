"""R0 preregistered H6 guard-candidate metric, distinct from episode validity."""
import numpy as np

METRIC = 'PHYSICAL_H6_GUARD_CANDIDATE_VECTOR_RATE_V1'


class FiniteBoundsRefusal(ValueError):
    pass


class Candidates:
    def __init__(self):
        self.chunks = []
        self.allowed = []

    def inspect(self, chunk):
        value = np.asarray(chunk)
        if value.shape != (6, 2):
            raise ValueError('Shape error: no complete H6 candidate query')
        self.chunks.append(value.copy())
        legal = np.isfinite(value).all(1) & (np.abs(value) <= 1).all(1)
        self.allowed.append(legal.copy())
        if not np.isfinite(value).all():
            raise FloatingPointError('Nonfinite candidate: UNKNOWN, preserved denominator')
        if not legal.all():
            raise FiniteBoundsRefusal('Finite out-of-bounds: reject whole H6 chunk')
        return value

    def counts(self, executed):
        total = len(self.chunks)*6
        legal = sum(int(x.sum()) for x in self.allowed)
        if type(executed) is not int or not 0 <= executed <= total:
            raise ValueError('Executed action count outside candidate count')
        return dict(metric=METRIC, L=legal, T=total, executed_vectors=executed,
                    unexecuted_candidates=total-executed,
                    rate=None if total==0 else legal/total,
                    passes_95=None if total==0 else 100*legal>=95*total)

    def arrays(self):
        return dict(physical_candidates=np.asarray(self.chunks,dtype=np.float32).reshape(-1,6,2),
                    legal_mask=np.asarray(self.allowed,dtype=bool).reshape(-1,6))
