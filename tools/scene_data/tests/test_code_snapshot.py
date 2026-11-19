import json,subprocess,sys,tempfile,unittest
import hashlib
from unittest.mock import patch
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
 def test_nested_frozen_entry_point_needs_no_git_and_binds_identical_code(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);parent=root/'parent/code_snapshot';driver=parent/'tools/scene_data';driver.mkdir(parents=True)
   (parent/'scene_baseline').mkdir();(parent/'scene_baseline/a.py').write_text('VALUE=3\n');(driver/'runner.py').write_text('pass\n')
   files={str(p.relative_to(parent)):hashlib.sha256(p.read_bytes()).hexdigest() for p in parent.rglob('*.py')}
   record=dict(commit='committed-test-revision',archive_sha256='original-archive',files=files)
   (parent/'snapshot.json').write_text(json.dumps(record));out=root/'child';out.mkdir()
   with patch('code_snapshot.subprocess.check_output',side_effect=AssertionError('Must not consult Git')):
    child,copied=freeze_code(out,driver)
    self.assertEqual(copied['files'],files);self.assertEqual(copied['commit'],record['commit'])
    self.assertEqual(copied['inherited_snapshot']['sha256'],hashlib.sha256((parent/'snapshot.json').read_bytes()).hexdigest())
    self.assertEqual(active_snapshot(child/'tools/scene_data'),(child/'snapshot.json').resolve())
    (parent/'scene_baseline/a.py').write_text('tampered')
    other=root/'other';other.mkdir()
    with self.assertRaisesRegex(ValueError,'Frozen code modified'):freeze_code(other,driver)
    self.assertFalse((other/'code_snapshot').exists())
    self.assertEqual((child/'scene_baseline/a.py').read_text(),'VALUE=3\n')
if __name__=='__main__':unittest.main()
