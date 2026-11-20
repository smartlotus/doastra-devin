import copy,shlex,unittest
from research.pi0_modelscope_env_20261028.offline_source_install import validate_probe,validate_installed,launcher_text,COMMITS,VERSIONS
class InstallTests(unittest.TestCase):
 def test_isolated_target_only(self):
  p=dict(platform='linux',python=[3,12,13],prefix='/v',base_prefix='/usr',config='include-system-site-packages = false')
  validate_probe(p)
  for k,v in [('platform','win32'),('python',[3,11,0]),('prefix','/usr'),('config','include-system-site-packages = true')]:
   bad=dict(p);bad[k]=v
   with self.assertRaises(ValueError):validate_probe(bad)
 def test_real_provenance_required(self):
  rows={n:dict(version=VERSIONS[n],direct_url=dict(url=f'https://github.com/huggingface/{n}.git',vcs_info=dict(vcs='git',commit_id=c,requested_revision=c))) for n,c in COMMITS.items()}
  validate_installed(rows)
  for field in ['commit_id','requested_revision','vcs']:
   bad=copy.deepcopy(rows);bad['lerobot']['direct_url']['vcs_info'][field]='wrong'
   with self.assertRaises(ValueError):validate_installed(bad)
 def test_launcher_quotes_literal_paths(self):
  script=launcher_text('/tmp/a b/python',"/tmp/a'$(echo bad)/adapter.py")
  tokens=shlex.split(script.splitlines()[1]);self.assertEqual(tokens[1],'/tmp/a b/python');self.assertEqual(tokens[3],"/tmp/a'$(echo bad)/adapter.py")
if __name__=='__main__':unittest.main()
