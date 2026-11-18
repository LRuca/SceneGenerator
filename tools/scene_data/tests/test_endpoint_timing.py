import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from make_timing_variant import endpoint_timeline


class EndpointTests(unittest.TestCase):
    def test_four_seconds_are_between_first_and_last_timestamps(self):
        indices=endpoint_timeline(4,24,96)
        self.assertEqual(len(indices),97);self.assertEqual((len(indices)-1)/24,4)
        self.assertEqual((indices[0],indices[-1]),(0,95))
        self.assertEqual(set(indices),set(range(96)))
        self.assertTrue(all(b>=a for a,b in zip(indices,indices[1:])))


if __name__=='__main__':unittest.main()
