import unittest
from research.pi0_modelscope_env_20261028.offline_git import translate

class OfflineGitTests(unittest.TestCase):
    def setUp(self):
        self.sources={'https://github.com/huggingface/lerobot.git':{'repository':'/cache/lerobot.git','commit':'a'*40}}
        self.url=next(iter(self.sources))

    def test_clone_uses_real_local_source_without_partial_filter(self):
        self.assertEqual(translate(['clone','--filter=blob:none','--quiet',self.url,'/dst'],self.sources),
                         ['clone','--local','--no-hardlinks','--quiet','/cache/lerobot.git','/dst'])

    def test_fetch_is_exact_and_preserves_shallow_boundary(self):
        self.assertEqual(translate(['fetch','-q',self.url,'a'*40],self.sources),
                         ['fetch','--update-shallow','-q','/cache/lerobot.git','a'*40])
        for args in [['fetch','-q',self.url,'b'*40],['fetch','origin'],['clone','--recursive',self.url,'/dst'],['clone','https://other.invalid/x','/dst']]:
            with self.assertRaises(ValueError): translate(args,self.sources)

    def test_read_only_git_output_is_not_emulated(self):
        args=['rev-parse','HEAD']
        self.assertEqual(translate(args,self.sources),args)

if __name__=='__main__': unittest.main()
