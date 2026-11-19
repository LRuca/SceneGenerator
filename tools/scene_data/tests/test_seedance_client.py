import hashlib,json,sys,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from seedance_client import submit,validate_package,query,digest

class Client:
 def __init__(self,fail=False):self.calls=[];self.fail=fail
 def upload(self,path):self.calls.append("upload");return {"bucketName":"test","filepath":"video"}
 def api(self,route,body=None):
  self.calls.append(route)
  if self.fail:raise RuntimeError("transport failure")
  return {"task_id":123,"status":"pending"}

class ProviderTests(unittest.TestCase):
 def fixture(self,root):
  (root/'references').mkdir()
  assets=['prompt.txt','white_model_reference.mp4','references/01_car.png']
  refs=[]
  for name in assets:
   p=root/name;p.write_bytes(name.encode());refs.append({'path':'/remote/'+p.name,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
  scene={'path':'/remote/scene.json','sha256':'bound'}
  manifest=dict(scene=scene,prompt=refs[0],reference_video=refs[1],references=[{'file':refs[2]}],model='seedance-2.5',provider_params={'seed':40124,'duration':-1})
  (root/'manifest.json').write_text(json.dumps(manifest))
  (root/'acceptance.json').write_text(json.dumps(dict(status='accepted_for_downstream_control_test',scene=scene)))
 def test_existing_task_never_submits_again(self):
  with tempfile.TemporaryDirectory() as folder:
   r=Path(folder);self.fixture(r);c=Client()
   self.assertEqual(submit(r,c)['task_id'],123);count=len(c.calls)
   self.assertEqual(submit(r,c)['task_id'],123);self.assertEqual(len(c.calls),count)
 def test_offline_export_regression_never_reaches_network(self):
  with tempfile.TemporaryDirectory() as folder:
   r=Path(folder);self.fixture(r);c=Client();approval=json.loads((r/'acceptance.json').read_text());approval['export_regression_only']=True;(r/'acceptance.json').write_text(json.dumps(approval))
   with self.assertRaisesRegex(ValueError,'cannot be submitted'):submit(r,c)
   self.assertEqual(c.calls,[]);self.assertFalse((r/'submission_attempt.json').exists())
 def test_uncertain_submit_blocks_paid_retry(self):
  with tempfile.TemporaryDirectory() as folder:
   r=Path(folder);self.fixture(r);c=Client(fail=True)
   with self.assertRaises(RuntimeError):submit(r,c)
   count=len(c.calls)
   with self.assertRaisesRegex(RuntimeError,'Unreconciled'):submit(r,c)
   self.assertEqual(len(c.calls),count)
 def test_changed_asset_or_unbound_approval_blocks_before_network(self):
  with tempfile.TemporaryDirectory() as folder:
   r=Path(folder);self.fixture(r);(r/'prompt.txt').write_text('changed');c=Client()
   with self.assertRaisesRegex(ValueError,'hash mismatch'):submit(r,c)
   self.assertEqual(c.calls,[]);self.assertFalse((r/'submission_attempt.json').exists())
 def test_query_keeps_immutable_history_and_does_not_submit(self):
  with tempfile.TemporaryDirectory() as folder:
   r=Path(folder);self.fixture(r);(r/'seedance_task.json').write_text(json.dumps({'task_id':123}));c=Client()
   query(r,c);query(r,c)
   self.assertEqual(len(list((r/'provider_history').glob('*.json'))),2)
   self.assertFalse((r/'submission_attempt.json').exists());self.assertTrue(all('query?' in x for x in c.calls))
 def test_current_package_requires_scene_bound_action_evidence_before_network(self):
  with tempfile.TemporaryDirectory() as folder:
   r=Path(folder);self.fixture(r);c=Client();m=json.loads((r/'manifest.json').read_text());m['schema']='scene_baseline.seedance_package.v16'
   (r/'manifest.json').write_text(json.dumps(m))
   with self.assertRaisesRegex(ValueError,'action evidence'):submit(r,c)
   self.assertEqual(c.calls,[])
   p=r/'action_preservation.json';p.write_text(json.dumps({'passed':False,'scenes':{'fit':m['scene']}}))
   m['action_preservation']={'path':'/remote/action_preservation.json','sha256':digest(p)};(r/'manifest.json').write_text(json.dumps(m))
   with self.assertRaisesRegex(ValueError,'action evidence failed'):submit(r,c)
   self.assertEqual(c.calls,[]);self.assertFalse((r/'submission_attempt.json').exists())
   p.write_text(json.dumps({'passed':True,'scenes':{'fit':{'sha256':'other-scene'}}}));m['action_preservation']['sha256']=digest(p);(r/'manifest.json').write_text(json.dumps(m))
   with self.assertRaisesRegex(ValueError,'another scene'):submit(r,c)
   self.assertEqual(c.calls,[])
   p.write_text(json.dumps({'passed':True,'scenes':{'fit':m['scene']}}));m['action_preservation']['sha256']=digest(p);(r/'manifest.json').write_text(json.dumps(m))
   with self.assertRaisesRegex(ValueError,'conditioning lineage'):submit(r,c)
   self.assertEqual(c.calls,[])
   lineage=r/'conditioning_lineage/quality.json';lineage.parent.mkdir();lineage.write_text(json.dumps({'passed':True,'scene':m['scene'],'reference_video_sha256':m['reference_video']['sha256']}))
   approval=json.loads((r/'acceptance.json').read_text());approval['conditioning_lineage']={'path':'/remote/quality.json','sha256':digest(lineage)};(r/'acceptance.json').write_text(json.dumps(approval))
   validate_package(r)
   bad={'passed':True,'scene':m['scene'],'reference_video_sha256':'other-media'};lineage.write_text(json.dumps(bad));approval['conditioning_lineage']['sha256']=digest(lineage);(r/'acceptance.json').write_text(json.dumps(approval))
   with self.assertRaisesRegex(ValueError,'media changed'):submit(r,c)
   self.assertEqual(c.calls,[])

 def test_v17_requires_bound_foreground_gate_before_any_network(self):
  with tempfile.TemporaryDirectory() as folder:
   r=Path(folder);self.fixture(r);c=Client();m=json.loads((r/'manifest.json').read_text());m['schema']='scene_baseline.seedance_package.v17'
   action=r/'action_preservation.json';action.write_text(json.dumps({'passed':True,'scenes':{'fit':m['scene']}}));m['action_preservation']={'path':'/remote/action.json','sha256':digest(action)}
   (r/'manifest.json').write_text(json.dumps(m))
   with self.assertRaisesRegex(ValueError,'foreground visibility evidence'):submit(r,c)
   gate=r/'foreground_exclusion.json';gate.write_text(json.dumps({'passed':False,'scene':m['scene']}));m['foreground_exclusion']={'path':'/remote/exclusion.json','sha256':digest(gate)};(r/'manifest.json').write_text(json.dumps(m))
   with self.assertRaisesRegex(ValueError,'foreground visibility evidence failed'):submit(r,c)
   gate.write_text(json.dumps({'passed':True,'scene':{'sha256':'other'}}));m['foreground_exclusion']['sha256']=digest(gate);(r/'manifest.json').write_text(json.dumps(m))
   with self.assertRaisesRegex(ValueError,'another scene'):submit(r,c)
   gate.write_text(json.dumps({'passed':True,'scene':m['scene']}));m['foreground_exclusion']['sha256']=digest(gate);(r/'manifest.json').write_text(json.dumps(m))
   lineage=r/'conditioning_lineage/quality.json';lineage.parent.mkdir();lineage.write_text(json.dumps({'passed':True,'scene':m['scene'],'reference_video_sha256':m['reference_video']['sha256']}))
   approval=json.loads((r/'acceptance.json').read_text());approval['conditioning_lineage']={'path':'/remote/lineage.json','sha256':digest(lineage)};(r/'acceptance.json').write_text(json.dumps(approval))
   validate_package(r)
   gate.write_text('{"changed":true}')
   with self.assertRaisesRegex(ValueError,'hash mismatch'):submit(r,c)
   self.assertEqual(c.calls,[]);self.assertFalse((r/'submission_attempt.json').exists())

if __name__=='__main__':unittest.main()
