import json,subprocess,sys,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from code_snapshot import freeze_code,snapshot_environment,active_snapshot
class CodeSnapshots(unittest.TestCase):
 def test_freeze_survives_checkout_changes_and_detects_tampering(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp)/'repo';root.mkdir();out=Path(tmp)/'run';out.mkdir()
   def git(*args):return subprocess.check_output(['git','-C',str(root),*args],stderr=subprocess.DEVNULL,text=True)
   git('init');(root/'scene_baseline').mkdir();(root/'tools/scene_data').mkdir(parents=True)
   f=root/'scene_baseline/runtime.py';f.write_text('VERSION = 1\n');(root/'tools/scene_data/runner.py').write_text('pass\n')
   git('add','.');git('-c','user.name=Test','-c','user.email=test@example.com','commit','-m','initial')
   snap,record=freeze_code(out,root/'tools/scene_data');self.assertEqual((snap/'scene_baseline/runtime.py').read_text(),'VERSION = 1\n')
   self.assertEqual(active_snapshot(snap/'tools/scene_data'),(snap/'snapshot.json').resolve())
   f.write_text('VERSION = 2\n')
   same,again=freeze_code(out,root);self.assertEqual(again['commit'],record['commit'])
   self.assertTrue(snapshot_environment(snap)['PYTHONPATH'].startswith(str(snap)))
   other=Path(tmp)/'other';other.mkdir()
   with self.assertRaisesRegex(ValueError,'Commit runtime'):freeze_code(other,root)
   (snap/'scene_baseline/runtime.py').write_text('tampered')
   with self.assertRaisesRegex(ValueError,'Frozen code modified'):freeze_code(out,root)
   with self.assertRaisesRegex(ValueError,'Frozen code modified'):active_snapshot(snap/'tools/scene_data')
 def test_legacy_resume_is_explicitly_rejected(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp);(p/'executions').mkdir()
   with self.assertRaisesRegex(ValueError,'Legacy/partial'):freeze_code(p,p)
if __name__=='__main__':unittest.main()
