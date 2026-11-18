"""Count independent source hashes separately from parser/geometry revisions.

A previous pass is not substituted for the latest failure. Each action check
keeps its revision and original desired action. No automatic training approval.
"""
import argparse,collections,hashlib,json
from pathlib import Path


def summarize(root):
 sources={};revision_statuses=collections.Counter()
 for recipe_file in sorted(Path(root).glob('batch_*/*/recipe.json')):
  run=recipe_file.parent;recipe=json.loads(recipe_file.read_text())
  meta=run/(recipe['id']+'_n50')/'run.json'
  if not meta.exists():continue
  source=json.loads(meta.read_text());key=source['rgb_sha256']
  item=sources.setdefault(key,{'source_sha256':key,'seed':source['seed'],
      'source_prompt_sha256':hashlib.sha256(source['prompt'].encode()).hexdigest(),
      'model':source['model'],'revisions':[]})
  result_file=run/'result.json';failure=run/'pipeline_failure.json'
  result=json.loads(result_file.read_text()) if result_file.exists() else json.loads(failure.read_text()) if failure.exists() else {'status':'incomplete_or_unclassified'}
  action_file=run/'source_action_quality.json'
  action=json.loads(action_file.read_text()) if action_file.exists() else None
  item['revisions'].append({'run':str(run),'status':result['status'],
      'original_expected_action':recipe['expected_action'],
      'original_source_action_checks':action,'training_accepted':False})
  revision_statuses[result['status']]+=1
 counts=collections.Counter()
 for item in sources.values():
  decisions=[all(c['passed'] for c in r['original_source_action_checks']) for r in item['revisions'] if r['original_source_action_checks']]
  # Contradictory estimates are evidence uncertainty, never a majority vote.
  category='unassessed' if not decisions else 'conflicting_estimates' if any(decisions) and not all(decisions) else 'action_estimate_passed' if all(decisions) else 'action_estimate_failed'
  item['original_action_evidence']=category;counts[category]+=1
 return {'unique_sources':len(sources),'revision_status_counts':dict(revision_statuses),
     'source_action_evidence_counts':dict(counts),'sources':list(sources.values()),
     'scope':'Hash-deduplicated sources, not a success rate of training data. Action estimates still require topology/visual checks. All revisions retained.',
     'automatic_training_acceptance':False}


def main():
 ap=argparse.ArgumentParser();ap.add_argument('--runs',required=True);ap.add_argument('--out',required=True);a=ap.parse_args()
 from runner import GAFU
 out=Path(a.out).resolve();root=Path(a.runs).resolve()
 if not out.is_relative_to(GAFU) or not root.is_relative_to(GAFU):raise ValueError('Paths outside workspace')
 report=summarize(root)
 with out.open('x') as f:json.dump(report,f,indent=2)
 print(json.dumps({k:v for k,v in report.items() if k!='sources'}))
if __name__=='__main__':main()
