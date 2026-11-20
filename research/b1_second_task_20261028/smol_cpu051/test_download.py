"""Offline real rejection cases; no HTTP requests."""
import importlib.util,json,hashlib
from pathlib import Path
p=Path(__file__).with_name('download.py'); spec=importlib.util.spec_from_file_location('bounded',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
m.OUT.mkdir(parents=True,exist_ok=True)
cases=[]
def reject(name,fn):
    try: fn()
    except AssertionError as ex: cases.append(dict(case=name,result='REJECTED',reason=str(ex)))
    else: raise AssertionError(name+' accepted')
for name,status,ran in [('200',200,'bytes 3-5/6'),('wrong_start',206,'bytes 2-5/6'),('wrong_end',206,'bytes 3-4/6'),('wrong_total',206,'bytes 3-5/7')]:
    raw=f'HTTP/1.1 {status} OK\r\nContent-Range: {ran}\r\nContent-Length: 3\r\n\r\n'.encode()
    reject(name,lambda raw=raw:m.response(raw,3,6))
m.response(b'HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 3-5/6\r\nContent-Length: 3\r\n\r\n',3,6)
fixture=m.RUN/'offline';fixture.mkdir(parents=True,exist_ok=True)
(fixture/'prefix').write_bytes(b'abc');(fixture/'suffix').write_bytes(b'def')
reject('wrong_whole_sha',lambda:m.combine(fixture/'prefix',fixture/'suffix',fixture/'bad_combined',6,'0'*64))
m.combine(fixture/'prefix',fixture/'suffix',fixture/'good_combined',6,hashlib.sha256(b'abcdef').hexdigest())
m.dump('OFFLINE_TEST.json',dict(rejected=cases,valid_206_and_combination='PASS',raw_non_utf8_decode=b'\xff'.decode('utf8','backslashreplace')))
print('PASS: five negative cases, valid206, actual assembled SHA, nonUTF8 safely decoded')
