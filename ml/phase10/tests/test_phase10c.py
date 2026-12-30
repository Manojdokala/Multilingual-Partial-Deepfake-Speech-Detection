import unittest,json,tempfile
from pathlib import Path
import numpy as np
from phase10_followup.protocol import validate_summary,PACKAGE,stats,paired,compact_test,NEW_ORDER,split_alias
from evaluation.independent_shards import write_shard,read_shard

class Phase10CTests(unittest.TestCase):
    def test_report_and_plan_order(self):
        d=json.loads((PACKAGE/"phase10b_expected.json").read_text())
        self.assertEqual(len(validate_summary(d)),3)
        self.assertEqual(len(NEW_ORDER),7)
        self.assertEqual(split_alias(NEW_ORDER[0]),("xlsr_only_control",42))
    def test_stats_and_pairs(self):
        v={str(s):{"f1":x,"thresholds":{}} for s,x in zip((42,43,44),(.6,.7,.8))}
        w={str(s):{"f1":x,"thresholds":{}} for s,x in zip((42,43,44),(.5,.6,.7))}
        self.assertAlmostEqual(stats(v)["f1"]["mean"],.7)
        self.assertAlmostEqual(stats(v)["f1"]["sample_std"],.1)
        self.assertAlmostEqual(paired(v,w)["f1"]["mean_difference"],.1)
    def test_shard_shape_and_separation(self):
        rows=[{"utterance_id":"sample","dataset":"HQ-MPSD"}]
        class Fake:
            def predict(self,row):
                return np.array([0,1,-1],np.int8),np.full(7,.4,np.float32),np.full((7,3),.6,np.float32)
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"shard.npz";plan={"fingerprint":"new_followup"}
            write_shard(p,rows,plan,Fake())
            data=read_shard(p,rows,plan);self.assertIsNotNone(data)
            self.assertEqual(data[3].shape,(7,3));self.assertIsNone(read_shard(p,rows,{"fingerprint":"original"}))
if __name__=="__main__":unittest.main()
