import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from query_track import query_track


class Predictor:
    def __init__(self,tracks):self.tracks=tracks;self.attempt=-1;self.anchor=None
    def handle_request(self,request):
        if request['type']=='start_session':self.attempt+=1;return {'session_id':'test'}
        if request['type']=='add_prompt':self.anchor=request['frame_index']
    def handle_stream_request(self,request):
        for t in range(10):
            yield {'frame_index':t,'outputs':{'out_obj_ids':np.arange(len(self.tracks[self.attempt])),
                       'out_binary_masks':self.tracks[self.attempt][:,t]}}


class QueryTests(unittest.TestCase):
    def track(self,frames,offset=0):
        q=np.zeros((1,10,16,16),bool);q[0,list(frames),4:8,4+offset:8+offset]=True;return q
    def run_query(self,tracks):
        saved=[]
        def retain(i,masks,ids):saved.append(masks.copy());return {'attempt':i}
        result=query_track(Predictor(tracks),'unused','same object',(10,16,16),retain)
        return result,saved
    def test_sparse_attempt_requires_identity_agreement_and_complete_requery(self):
        (mask,attempts,issue),saved=self.run_query([self.track(range(6)),self.track(range(10))])
        self.assertIsNone(issue);self.assertEqual(len(attempts),2);self.assertEqual(len(saved),2)
        self.assertEqual(int(mask.any((1,2)).sum()),10);self.assertEqual(attempts[1]['anchor_frame'],0)
    def test_identity_conflict_and_ambiguity_stop(self):
        (_,attempts,issue),_=self.run_query([self.track(range(6)),self.track(range(10),6)])
        self.assertEqual(issue,'unresolved_cross_query_identity')
        (_,attempts,issue),_=self.run_query([np.repeat(self.track(range(6)),2,axis=0)])
        self.assertEqual(issue,'ambiguous_segmentation');self.assertEqual(len(attempts),1)
    def test_disjoint_short_attempts_cannot_be_union_filled(self):
        (_,attempts,issue),_=self.run_query([self.track(range(4)),self.track(range(6,10))])
        self.assertEqual(issue,'unresolved_cross_query_identity')


if __name__=='__main__':unittest.main()
