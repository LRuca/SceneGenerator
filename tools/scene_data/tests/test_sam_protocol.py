import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from sam_protocol import propagation_requests,propagate

class CachedPredictor:
 def __init__(self):self.cache={};self.history=[]
 def handle_stream_request(self,request):
  direction=request['propagation_direction'];self.history.append(direction)
  # Simulate deployed boundary cache transition: second pass fetches.
  frames=([48] if direction=='forward' else range(47,-1,-1))
  for t in frames:
   if len(self.history)==1:self.cache[t]=True
   yield {'frame_index':t,'nonempty':self.cache.get(t,False)}

class ProtocolTest(unittest.TestCase):
 def test_order_avoids_empty_reverse_cache(self):
  p=CachedPredictor();responses=list(propagate(p,'session',48,49))
  self.assertEqual(p.history,['backward','forward'])
  self.assertEqual(sum(r['nonempty'] for r in responses),48)
  self.assertEqual({r['frame_index'] for r in responses},set(range(49)))
 def test_earlier_queries_unchanged(self):
  for t in [0,24]:self.assertEqual(propagation_requests('s',t,49),[{'type':'propagate_in_video','session_id':'s','propagation_direction':'both','start_frame_index':t}])
  with self.assertRaises(ValueError):propagation_requests('s',49,49)
if __name__=='__main__':unittest.main()
