"""Revisions must not inflate independent sample or success counts."""
import json,sys,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from summarize_sources import summarize

class InventoryTests(unittest.TestCase):
 def test_dedup_and_preserve_conflicting_action_estimates(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp)
   for batch,sha,decision in [('batch_001','same_rgb',False),('batch_002','same_rgb',True),('batch_003','new_rgb',None)]:
    run=root/batch/'case';src=run/'case_n50';src.mkdir(parents=True)
    (run/'recipe.json').write_text(json.dumps({'id':'case','expected_action':'open_hold'}))
    (src/'run.json').write_text(json.dumps({'rgb_sha256':sha,'seed':42,'prompt':'same prompt','model':'test'}))
    (run/'result.json').write_text(json.dumps({'status':'visual_review_required' if decision else 'rejected_observation_quality'}))
    if decision is not None:(run/'source_action_quality.json').write_text(json.dumps([{'passed':decision}]))
   d=summarize(root)
   self.assertEqual(d['unique_sources'],2)
   self.assertEqual(d['source_action_evidence_counts'],{'conflicting_estimates':1,'unassessed':1})
   self.assertEqual(sum(d['revision_status_counts'].values()),3)
   self.assertFalse(d['automatic_training_acceptance'])
   self.assertEqual(len(d['sources'][0]['revisions']),2)
if __name__=='__main__':unittest.main()
