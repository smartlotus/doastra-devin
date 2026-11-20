"""Read-only closure verification; does not rebuild, install, load models or import native code."""
from pathlib import Path
import base64,csv,email,hashlib,io,json,sys,zipfile
ROOT=Path(__file__).resolve().parents[3]
def main():
    c=json.loads((ROOT/'reports/b1_second_task_20261029/smol_runtime090/ARTIFACTS.json').read_text())
    assert len(c['artifacts'])==4
    for a in c['artifacts']:
        raw=(ROOT/a['path']).read_bytes()
        assert len(raw)==a['bytes'] and hashlib.sha256(raw).hexdigest()==a['sha256']
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            names=z.namelist(); assert len(names)==len(set(names)) and z.testzip() is None
            meta=[x for x in names if x.endswith('.dist-info/METADATA')]; assert len(meta)==1
            m=email.message_from_bytes(z.read(meta[0])); assert m['Name'].lower()==a['name'] and m['Version']==a['version']
            record=[x for x in names if x.endswith('.dist-info/RECORD')]; assert len(record)==1
            seen=set()
            for name,h,n in csv.reader(io.StringIO(z.read(record[0]).decode())):
                assert name not in seen; seen.add(name)
                if name==record[0]: assert not h and not n; continue
                data=z.read(name); assert int(n)==len(data)
                assert h=='sha256='+base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b'=').decode()
            assert seen=={x for x in names if not x.endswith('/')}
    sys.dont_write_bytecode=True
    def audit(event,args):
        if event in ('socket.__new__','socket.connect','socket.getaddrinfo','subprocess.Popen','os.system'):
            raise RuntimeError('verification offline: '+event)
    sys.addaudithook(audit)
    # zipimport executes pure Python payload directly, with no installation or extraction.
    sys.path[:0]=[str(ROOT/a['path']) for a in c['artifacts'] if a['name'] in ('docopt','num2words')]
    from num2words import num2words
    from docopt import docopt
    assert num2words(42)=='forty-two'
    parsed=docopt('Usage: demo [--flag] <name>',argv=['--flag','alice'])
    assert parsed['--flag'] and parsed['<name>']=='alice'
    assert c['preserved_cloud_versions']['torchvision']=='0.25.0+cu128'
    print(json.dumps(dict(status='PASS',artifact_count=4,all_record_hashes=True,num2words_42=num2words(42),docopt_parsed=dict(parsed),install=False,native_import=False,model=False,training=False)))
if __name__=='__main__': main()
