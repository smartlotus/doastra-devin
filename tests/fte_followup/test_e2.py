import numpy as np
from research.fte_followup.e2 import ShortRecovery


class Student:
    def chunk(self,window):
        return np.zeros((6,2),dtype=np.float32)
    def synchronize(self):
        pass


class Teacher:
    def begin_episode(self,seed):
        self.calls = 0
    def chunk(self,window):
        self.calls += 1
        return np.ones((6,2),dtype=np.float32)*.001
    def synchronize(self):
        pass


def test_short_recovery_caps_queries_and_resets_between_episodes():
    teacher = Teacher()
    server = ShortRecovery(Student(),teacher)
    outputs = [server.chunk([{},{}]) for _ in range(167)]
    assert teacher.calls == 8
    admitted = [row for row in server.events if row['teacher_assistance']]
    assert len(admitted)==8
    assert all(b['step']-a['step']>=60 for a,b in zip(admitted,admitted[1:]))
    assert sum(np.any(block) for block in outputs)==8
    server.begin_episode(123)
    assert server.queries==0 and teacher.calls==0
    assert not np.any(server.chunk([{},{}]))


def test_moving_student_does_not_trigger_truth_based_takeover():
    class Moving(Student):
        def __init__(self):
            self.calls=0
        def chunk(self,window):
            self.calls+=1
            return np.full((6,2),self.calls*.01,dtype=np.float32)
    teacher = Teacher()
    server = ShortRecovery(Moving(),teacher)
    for _ in range(167):
        server.chunk([{},{}])
    assert teacher.calls==0
    assert not any(event['teacher_assistance'] for event in server.events)
