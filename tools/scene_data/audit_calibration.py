"""Compare immutable geometry checkpoints without fitting or inheriting approval."""
import argparse,json
from pathlib import Path
from scene_baseline.review_scene_v16 import review
from scene_baseline.storage import reference

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);ap.add_argument('--out',required=True);a=ap.parse_args()
 root=Path(a.run);out=Path(a.out);out.mkdir(exist_ok=False)
 checkpoints={'initial':root/'initial/scene.json','calibrated':root/'rigid_calibration/locked/scene.json','fitted':root/'fit/scene.json'}
 reports={}
 for before,after in [('initial','calibrated'),('calibrated','fitted')]:
  r=review(checkpoints[before],checkpoints[after],out/(before+'_to_'+after))
  reports[before+'_to_'+after]={'before':r['before']['per_entity'],'after':r['after']['per_entity'],'issues':r['issues']}
 with (out/'audit.json').open('x') as f:json.dump({'checkpoints':{k:reference(v) for k,v in checkpoints.items()},'comparisons':reports,'refit':False,'training_accepted':False},f,indent=2)

if __name__=='__main__':main()
