from manipulation_lab.runtime import process_inventory


def test_disappearing_parent_does_not_abort_inventory(monkeypatch):
    import psutil
    class Own:
        pid = 1
        def parent(self):
            raise psutil.NoSuchProcess(2)
    class Other:
        pid = 3
        info = {'pid': 3, 'name': 'python.exe'}
        def create_time(self):
            return 3.0
        def cmdline(self):
            return ['python', '-m', 'another_compute_worker']
    monkeypatch.setattr(psutil, 'Process', lambda: Own())
    monkeypatch.setattr(psutil, 'process_iter', lambda fields: [Other()])
    result = process_inventory()
    assert result == [{'pid': 3, 'created': 3.0, 'command': ['python', '-m', 'another_compute_worker']}]
