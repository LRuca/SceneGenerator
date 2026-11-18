import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from observation_evidence import needs_more_query_evidence,attempt_identity_agreement
class QueryAgreement(unittest.TestCase):
 def test_sparse_evidence_is_not_identity_proof(self):
  self.assertTrue(needs_more_query_evidence([],[]))
  self.assertTrue(needs_more_query_evidence(['a'],[2]))
  self.assertFalse(needs_more_query_evidence(['a','b'],[2,49]))
  self.assertFalse(needs_more_query_evidence(['a'],[49]))
 def test_same_object_can_extend_but_disjoint_cannot(self):
  sparse=np.zeros((49,10,10),bool);sparse[23:25,2:7,2:7]=True
  dense=np.zeros_like(sparse);dense[:,2:7,2:7]=True
  self.assertTrue(attempt_identity_agreement(sparse,dense)['passed'])
  self.assertFalse(attempt_identity_agreement(sparse,np.roll(dense,5,2))['passed'])
  dense[24]=False
  self.assertFalse(attempt_identity_agreement(sparse,dense)['passed'])
if __name__=='__main__':unittest.main()
