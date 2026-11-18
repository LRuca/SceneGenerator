"""Sparse or ambiguous segmentation must stop before geometric optimization."""
from pathlib import Path
import json,sys,tempfile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from runner import binding

def test_binding_gate():
 with tempfile.TemporaryDirectory() as tmp:
  root=Path(tmp);folder=root/'sam/lid';folder.mkdir(parents=True)
  def check(ids,visible):
   (folder/'manifest.json').write_text(json.dumps({'candidate_ids':ids,'visible_frames':visible,'data':{'path':'unused.npz'}}))
   try:return binding(root,'lid')
   except ValueError:return None
  assert check(['a'],[6]) is None
  assert check(['a','b'],[49,49]) is None
  assert check([],[]) is None
  assert check(['a'],[49])['candidate']=='a'

if __name__=='__main__':
 test_binding_gate();print('PASS sparse and ambiguous observation gates')
