"""Re-evaluate a frozen fit with new review code; never refit or inherit approval."""
import argparse,json,subprocess
from pathlib import Path
from runner import GAFU,ref,write
from quality import geometry_contract

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);ap.add_argument('--out',required=True);a=ap.parse_args();old=Path(a.run).resolve();out=Path(a.out).resolve()
 if not old.is_relative_to(GAFU) or not out.is_relative_to(GAFU):raise ValueError('Paths outside workspace')
 recipe=json.loads((old/'recipe.json').read_text());result=json.loads((old/'result.json').read_text())
 out.mkdir(parents=True,exist_ok=False);write(out/'recipe.json',recipe)
 for name in ['initial','fit','render',recipe['id']+'_n50']:(out/name).symlink_to(old/name,target_is_directory=True)
 if (old/'observed_action_label.json').exists():(out/'observed_action_label.json').symlink_to(old/'observed_action_label.json')
 from scene_baseline.review_scene_v16 import review
 from scene_baseline.component_quality import evaluate
 reviewed=review(out/'initial/scene.json',out/'fit/scene.json',out/'review');components=evaluate(out/'fit/scene.json',out/'components.json')
 quality=geometry_contract(components['summary'],reviewed['issues'])
 write(out/'review_revision.json',{'origin_result':ref(old/'result.json'),'origin_recipe':ref(old/'recipe.json'),'scene':ref(old/'fit/scene.json'),'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'scope':'review only; exact same fit and rendered video; no approval inherited'})
 result.update(status='visual_review_required' if quality['passed'] else 'rejected_geometry_quality',recipe=ref(out/'recipe.json'),geometry_quality=quality,components=components['summary'],seedance_submission_allowed=False)
 write(out/'result.json',result);print('REVIEW REVISION',result['status'],flush=True)

if __name__=='__main__':main()
