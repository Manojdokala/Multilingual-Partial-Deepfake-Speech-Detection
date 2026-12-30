import unittest
from phase10_control.repeat_protocol import METRICS,summarize_model,paired_differences
class StatisticsTests(unittest.TestCase):
    def row(self,v):return {k:v for k in METRICS}
    def test_mean_sample_sd(self):
        d={42:self.row(.6),43:self.row(.7),44:self.row(.8)}
        r=summarize_model(d)["partial_frame_ap"]
        self.assertAlmostEqual(r["mean"],.7);self.assertAlmostEqual(r["sample_std"],.1);self.assertEqual(r["n"],3)
    def test_pairing(self):
        x={42:self.row(.8),43:self.row(.9)};y={42:self.row(.7),44:self.row(.6)}
        d=paired_differences(x,y)["partial_frame_f1_0_5"]
        self.assertEqual(d["paired_seeds"],[42]);self.assertAlmostEqual(d["mean_difference"],.1)
        self.assertIsNone(d["sample_std"])
    def test_invalid(self):
        with self.assertRaises(ValueError):summarize_model({42:self.row(float("nan"))})
if __name__=="__main__":unittest.main()
