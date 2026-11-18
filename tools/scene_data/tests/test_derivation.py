"""Derived semantic masks preserve raw evidence and declare their operation."""
import hashlib,json,sys,tempfile
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from runner import derive,ref

def test_mask_operations():
 with tempfile.TemporaryDirectory() as tmp:
  root=Path(tmp);(root/'geometry').mkdir();(root/'geometry/manifest.json').write_text('{}')
  a=np.zeros((49,30,30),bool);a[:,3:16,3:20]=True
  b=np.zeros_like(a);b[:,10:23,3:20]=True
  raw=[]
  for name,mask in [('head',a),('face',b)]:
   p=root/'sam'/name;p.mkdir(parents=True);np.savez_compressed(p/'masks.npz',masks=mask[None],ids=np.array([name]))
   (p/'manifest.json').write_text(json.dumps({'candidate_ids':[name],'visible_frames':[49],'data':ref(p/'masks.npz')}));raw.append((p/'masks.npz',hashlib.sha256((p/'masks.npz').read_bytes()).hexdigest()))
  for name,op,expected in [('whole','union',a|b),('remaining','subtract',a&~b)]:
   value=derive(root,'head','face',name,op)
   with np.load(value['data']['path']) as z:assert np.array_equal(z['masks'][0],expected)
   meta=json.loads(Path(value['manifest']['path']).read_text());assert meta['derivation']['operation']==op
  for path,digest in raw:assert hashlib.sha256(path.read_bytes()).hexdigest()==digest

if __name__=='__main__':
 test_mask_operations();print('PASS union/subtraction, provenance and immutable raw observations')
