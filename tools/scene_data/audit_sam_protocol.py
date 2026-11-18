"""Immutable same-query comparison of SAM boundary propagation requests."""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parent))

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--source',required=True);ap.add_argument('--query',required=True);ap.add_argument('--frame',type=int,required=True);ap.add_argument('--out',required=True);a=ap.parse_args()
 from runner import GAFU,ref
 src=Path(a.source).resolve();out=Path(a.out).resolve()
 if not src.is_relative_to(GAFU) or not out.is_relative_to(GAFU):raise ValueError('Outside workspace')
 out.mkdir(exist_ok=False);frames=out/'frames';frames.mkdir()
 rgb=np.load(src/'rgb.npy');n=len(rgb)
 for t,frame in enumerate(rgb):Image.fromarray((frame*255).clip(0,255).astype('uint8')).save(frames/f'{t:05d}.jpg',quality=95)
 import torch
 from sam3.model_builder import build_sam3_video_predictor
 torch.set_num_threads(8)
 predictor=build_sam3_video_predictor(checkpoint_path=str(GAFU/'sceneblocker/baseline/weights/facebook/sam3/sam3.pt'),gpus_to_use=[0],compile=False)
 reports=[]
 for direction in ['both','backward']:
  p=out/direction;p.mkdir();start=time.perf_counter();instances={};seen=[]
  sid=predictor.handle_request({'type':'start_session','resource_path':str(frames)})['session_id']
  try:
   seed=predictor.handle_request({'type':'add_prompt','session_id':sid,'frame_index':a.frame,'text':a.query})
   seed_ids=seed['outputs']['out_obj_ids'].tolist();seed_masks=np.asarray(seed['outputs']['out_binary_masks'])
   np.savez_compressed(p/'seed.npz',ids=np.array(seed_ids),masks=seed_masks)
   for resp in predictor.handle_stream_request({'type':'propagate_in_video','session_id':sid,'propagation_direction':direction,'start_frame_index':a.frame}):
    t=resp['frame_index'];seen.append(t);r=resp['outputs'];masks=r['out_binary_masks']
    if torch.is_tensor(masks):masks=masks.cpu().numpy()
    for j,oid in enumerate(r['out_obj_ids'].tolist()):instances.setdefault(int(oid),np.zeros(rgb.shape[:3],bool))[t]=np.asarray(masks[j],bool).squeeze()
  finally:predictor.handle_request({'type':'close_session','session_id':sid})
  keys=sorted(instances);masks=np.stack([instances[k] for k in keys]) if keys else np.empty((0,*rgb.shape[:3]),bool)
  np.savez_compressed(p/'masks.npz',masks=masks,ids=np.array(keys))
  report={'direction':direction,'query':a.query,'frame':a.frame,'seed_ids':seed_ids,'streamed_frames':seen,'candidate_ids':keys,'visible_frames':masks.any((2,3)).sum(1).tolist(),'seconds':time.perf_counter()-start,'data':ref(p/'masks.npz')};reports.append(report);print(json.dumps(report),flush=True)
 predictor.shutdown()
 (out/'audit.json').write_text(json.dumps({'source':ref(src/'run.json'),'comparisons':reports,'thresholds_unchanged':True},indent=2))
if __name__=='__main__':main()
