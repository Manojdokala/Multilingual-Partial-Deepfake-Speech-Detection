import unittest,tempfile,pathlib
import numpy as np
from phase10_control.protocol import expected_targets,verify_cache_targets
from training.hybrid_selection import key_for
try:
    import torch
except ImportError:
    torch=None

class SourceMaskTests(unittest.TestCase):
    def test_boundary_and_mask(self):
        r={"duration_s":.06,"sample_rate":24000,"intervals":[[0,.03,0],[.03,.06,1]]}
        np.testing.assert_array_equal(expected_targets(r),[0,-1,1])
    def test_cache_targets(self):
        r={"utterance_id":"sample","duration_s":.04,"sample_rate":16000,"intervals":[[0,.04,1]]}
        with tempfile.TemporaryDirectory() as td:
            p=pathlib.Path(td)/(key_for(r)+".npz")
            np.savez(p,targets=np.array([1,1],np.int8))
            self.assertEqual(verify_cache_targets({"train":[r]},td)["train"]["known_frames"],2)
            np.savez(p,targets=np.array([0,1],np.int8))
            with self.assertRaises(RuntimeError):verify_cache_targets({"train":[r]},td)
    def test_missing_cache(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(FileNotFoundError):
                verify_cache_targets({"validation":[{"utterance_id":"missing"}]},td)

@unittest.skipIf(torch is None,"PyTorch unavailable")
class ModelTests(unittest.TestCase):
    def test_same_shared_initialization_and_no_mel_dependency(self):
        from models.adaptive_hybrid import AdaptiveHybrid
        from phase10_control.model import SSLOnlyControl
        torch.manual_seed(42);full=AdaptiveHybrid()
        torch.manual_seed(42);control=SSLOnlyControl()
        self.assertEqual(list(full.state_dict()),list(control.state_dict()))
        for k,v in full.state_dict().items():torch.testing.assert_close(v,control.state_dict()[k],rtol=0,atol=0)
        control.eval();x=torch.randn(2,9,1024);m=torch.randn(2,9,64);a=torch.randn(2,9,3)
        mask=torch.tensor([[True]*9,[True]*7+[False]*2])
        out=control(x,m,a,mask,.5);other=control(x,m*100,a*100,mask,.5)
        for b,c in zip(out,other):torch.testing.assert_close(b,c,rtol=0,atol=0)
        self.assertEqual(out[0].shape,(2,9));self.assertEqual(out[1].shape,(2,));self.assertEqual(out[2].shape,(2,3))
        torch.testing.assert_close(out[3],torch.ones_like(out[3]))
        torch.testing.assert_close(out[4].sum(-1),torch.ones(2,9))
    def test_backward(self):
        from phase10_control.model import SSLOnlyControl
        model=SSLOnlyControl().train()
        out=model(torch.randn(1,6,1024),None,None,torch.ones(1,6,dtype=torch.bool),.5)
        sum(t.square().mean() for t in out[:3]).backward()
        self.assertTrue(all(p.grad is None for p in model.spec.parameters()))
        self.assertTrue(all(p.grad is None for p in model.fusion_gate.parameters()))
        self.assertTrue(model.ssl[1].weight.grad is not None)
        self.assertTrue(torch.isfinite(model.ssl[1].weight.grad).all())
if __name__=="__main__":unittest.main()
