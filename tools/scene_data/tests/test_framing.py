import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from quality import framing_contract,spatial_contract


def row(t,border=False,known=True):
    return {'frame':t,'known':known,'center':[.8,.6],'visible_area':.04,'touches_border':border}


class FramingTests(unittest.TestCase):
    def test_same_center_area_cannot_excuse_crop(self):
        ref=[row(i) for i in range(10)];gen=[row(i,i<3) for i in range(10)]
        self.assertTrue(spatial_contract(ref,gen)['passed'])
        report=framing_contract(ref,gen)
        self.assertFalse(report['passed']);self.assertEqual(report['unexpected_crop_frames'],[0,1,2])

    def test_existing_crop_and_full_visibility_are_preserved(self):
        ref=[row(i,i<3) for i in range(10)]
        self.assertTrue(framing_contract(ref,ref)['passed'])
        self.assertTrue(framing_contract(ref,[row(i) for i in range(10)])['passed'])

    def test_missing_border_evidence_is_not_false_full_visibility(self):
        ref=[row(i) for i in range(10)];gen=[row(i,known=i<7) for i in range(10)]
        self.assertEqual(framing_contract(ref,gen)['status'],'insufficient_evidence')
        self.assertFalse(framing_contract(ref,[{k:v for k,v in r.items() if k!='touches_border'} for r in ref])['passed'])


if __name__=='__main__':unittest.main()
