"""Recheck immutable completed runs with the current contracts, without refitting."""
import argparse,json,subprocess
from pathlib import Path
from quality import motion_contract,component_contract,geometry_contract

def audit(run):
 recipe=json.loads((run/'recipe.json').read_text());result={'run':str(run),'training_accepted':False}
 old=run/'result.json'
 if old.exists():result['original_result']=json.loads(old.read_text())
 scene=run/'initial/scene.json'
 if not scene.exists():
  result['status']=result.get('original_result',{}).get('status','unresolved_geometry');return result
 actions=[]
 for e in json.loads(scene.read_text())['entities']:
  h=e.get('initialization',{}).get('hinge_sequence')
  if h:actions.append(motion_contract(h['angles_deg'],recipe['expected_action']))
 result['action']=actions
 component=result.get('original_result',{}).get('components')
 if component:
  review=run/'review/review.json'
  issues=json.loads(review.read_text())['issues'] if review.exists() else [{'issue':'missing_joint_ownership_review'}]
  result['geometry']=geometry_contract(component,issues)
 if any('unsupported_state_jump' in x['issues'] for x in actions):result['status']='unresolved_action_evidence'
 elif not actions or not all(x['passed'] for x in actions):result['status']='rejected_source_action'
 elif not component:result['status']='incomplete_geometry_evaluation'
 elif not result['geometry']['passed']:result['status']='rejected_geometry_quality'
 else:result['status']='visual_review_required'
 return result

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);ap.add_argument('--out',required=True);a=ap.parse_args()
 from runner import GAFU
 out=Path(a.out).resolve()
 if not out.is_relative_to(GAFU):raise ValueError('Output outside workspace')
 result=audit(Path(a.run));result['code_commit']=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
 with out.open('x') as f:json.dump(result,f,indent=2)
 print(result['status'])
