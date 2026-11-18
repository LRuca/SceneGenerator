"""Evidence ambiguity is rejectable data; configuration and runtime errors are not."""
import contextlib,io,json,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from observation_evidence import ObservationEvidenceError,unique_parent_manifest
import run_pipeline,runner

class EvidenceFailures(unittest.TestCase):
 def test_parent_identity(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp)/'manifest.json'
   for ids in ([],['a','b']):
    p.write_text(json.dumps({'candidate_ids':ids}))
    with self.assertRaises(ObservationEvidenceError) as cm:unique_parent_manifest(p)
    self.assertEqual(cm.exception.evidence['candidate_ids'],ids)
   p.write_text(json.dumps({'candidate_ids':['a']}))
   self.assertEqual(unique_parent_manifest(p)['candidate_ids'],['a'])
   p.write_text('{}')
   with self.assertRaises(KeyError):unique_parent_manifest(p)
   p.unlink()
   with self.assertRaises(FileNotFoundError):unique_parent_manifest(p)
 def test_blocked_child_not_bound_even_with_raw_track(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp)/'sam/lid';p.mkdir(parents=True)
   (p/'manifest.json').write_text(json.dumps({'status':'blocked_observation_evidence','candidate_ids':['raw'],'evidence_issue':{'issue':'unresolved_parent_identity'}}))
   with self.assertRaisesRegex(ValueError,'Blocked observation'):runner.binding(Path(tmp),'lid')
 def test_actual_failed_stage_recorded(self):
  import subprocess
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp).resolve();recipe=p/'input.json';recipe.write_text(json.dumps({'id':'test'}))
   exc=subprocess.CalledProcessError(7,['fake'])
   with patch.object(sys,'argv',['run_pipeline','--recipe',str(recipe),'--out',str(p/'out')]),patch.object(runner,'GAFU',p),patch.object(run_pipeline.subprocess,'run',side_effect=exc),contextlib.redirect_stdout(io.StringIO()):
    with self.assertRaises(subprocess.CalledProcessError):run_pipeline.main()
   report=json.loads((p/'out/pipeline_failure.json').read_text())
   self.assertEqual((report['stage'],report['returncode']),('source',7))
   self.assertFalse(report['seedance_submission_allowed'])

if __name__=='__main__':unittest.main()
