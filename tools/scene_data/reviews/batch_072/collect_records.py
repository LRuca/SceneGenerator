from pathlib import Path
import json,hashlib,tarfile
B=Path('/home/tione/notebook/home/keithanwang/vlm-vla/gafu/sceneblocker/scene_data_runs/batch_072');receipt={}
read=lambda p:json.loads(p.read_text()) if p.exists() else None
for d in sorted(B.iterdir()):
 if not d.is_dir() or not (d/'recipe.json').exists():continue
 recipe=read(d/'recipe.json');s=d/(recipe['id']+'_n50');meta=read(s/'run.json') or {}
 r=dict(source_sha256=hashlib.sha256((s/'rgb.mp4').read_bytes()).hexdigest(),source_metadata=meta,source_reused=(d/'source_reuse.json').exists(),geometry_reused=(d/'geometry_reuse.json').exists(),result=read(d/'result.json'),decision=read(d/'agent_decision.json'),fit_report=read(d/'fit/report.json'),frozen_producer_commit=read(d/'code_snapshot/snapshot.json')['commit'])
 r['stage_timing_approx_seconds']={}
 for f in (d/'logs').glob('*.log'):
  starts=list((d/'executions').glob(f.stem+'_*.json'))
  if starts:r['stage_timing_approx_seconds'][f.stem]=round(max(0,f.stat().st_mtime-min(x.stat().st_mtime for x in starts)),2)
 r['timing_method']='Execution record mtime to last stage log write, approximate; source_metadata contains measured diffusion timing.'
 receipt[d.name]=r
(B/'upstream_receipt.json').write_text(json.dumps(receipt,indent=2))
with tarfile.open('/tmp/records072.tar','w') as tar:
 for d in B.iterdir():
  if not d.is_dir():continue
  for n in ['agent_decision.json','agent_review_packet.json','agent_review_input.json','result.json','source_reuse.json','geometry_reuse.json','review_policy.json','recipe.json','fit/report.json','source_action_quality.json','components.json','render/render_review.json','render/semantic_legend.json']:
   p=d/n
   if p.is_file():tar.add(p,arcname=str(p.relative_to(B)))
 tar.add(B/'upstream_receipt.json',arcname='upstream_receipt.json')
print('Collected',list(receipt))
