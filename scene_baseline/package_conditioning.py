"""Prepare appearance-only image references and an accepted proxy video."""
import argparse,json,hashlib,shutil
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import distance_transform_edt
from scene_baseline.storage import new_run,reference,write_json,verify,read_json
from scene_baseline.scene import load_scene


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--scene',required=True);ap.add_argument('--run',required=True);ap.add_argument('--render',required=True);ap.add_argument('--spec',required=True);ap.add_argument('--out',required=True);a0=ap.parse_args()
    s,m,a=load_scene(a0.scene);spec=read_json(a0.spec);run=Path(a0.run)
    agent_flow=spec.get('review_policy')=='agent_review_v1'
    if agent_flow:
        from tools.scene_data.agent_review import validate_decision
        decision_path=verify(spec['agent_decision']);decision=validate_decision(decision_path.parent)
        packet_path=verify(decision['packet']);packet=read_json(packet_path)
        if packet['evidence']['scene']!=reference(a0.scene) or decision['control_prompt']!=spec['prompt']:
            raise ValueError('Agent reviewed another scene or prompt')
    else:
        if 'action_preservation' not in spec:raise ValueError('Conditioning requires a bound final-proxy action audit')
        action_path=verify(spec['action_preservation']);action_gate=read_json(action_path)
        if not action_gate['passed'] or action_gate['scenes']['fit']!=reference(a0.scene):raise ValueError('Conditioning action audit failed or belongs to another scene')
        if 'foreground_exclusion' not in spec:raise ValueError('Conditioning requires a bound foreground visibility audit')
        exclusion_path=verify(spec['foreground_exclusion']);exclusion=read_json(exclusion_path)
        if not exclusion['passed'] or exclusion['scene']!=reference(a0.scene):raise ValueError('Conditioning foreground visibility audit failed or belongs to another scene')
    render_review=read_json(Path(a0.render)/'render_review.json')
    if render_review['scene']!=reference(a0.scene):raise ValueError('Conditioning render belongs to another scene')
    p=new_run(a0.out);refs=p/'references';refs.mkdir()
    semantic_evidence={}
    legend=Path(a0.render)/'semantic_legend.json'
    if legend.exists():
        shutil.copyfile(legend,p/'semantic_legend.json')
        semantic_evidence['semantic_legend']=reference(p/'semantic_legend.json')
    if agent_flow:
        shutil.copyfile(decision_path,p/'agent_decision.json');shutil.copyfile(packet_path,p/'agent_review_packet.json')
    else:
        shutil.copyfile(action_path,p/'action_preservation.json');shutil.copyfile(exclusion_path,p/'foreground_exclusion.json')
    import imageio.v2 as iio
    raw=iio.mimread(Path(a0.render)/'identity.mp4')
    # The endpoint span matches the declared shot duration; the container
    # includes the final displayed frame.
    duration=spec.get('duration_s',4)
    if type(duration) is not int or not 4 <= duration <= 15:
        raise ValueError('Conditioning duration must be an integer from 4 to 15 seconds')
    output_frames=duration*24+1
    idx=np.linspace(0,len(raw)-1,output_frames).round().astype(int)
    iio.mimwrite(p/'white_model_reference.mp4',[np.asarray(Image.fromarray(raw[t]).resize((720,720))) for t in idx],fps=24,codec='libx264',macro_block_size=1,quality=8)
    items=[];allmasks={}
    for item in spec['references']:
        eid=item['entity']
        mask_entity=item.get('mask_entity',eid)
        if (run/'sam'/mask_entity/'masks.npz').exists():
            with np.load(run/'sam'/mask_entity/'masks.npz') as z:
                if len(z['masks']):allmasks[eid]=z['masks'][0]
    for j,item in enumerate(spec['references']):
        eid=item['entity'];kind=item['role'];dest=refs/f'{j+1:02d}_{eid}_{kind}.png'
        if kind=='appearance_only':
            mask=allmasks[eid].copy()
            for other in item.get('exclude_masks',[]):
                if other in allmasks:mask&=~allmasks[other]
            areas=mask.sum((1,2));t=int(item.get('frame',np.argmax(areas)))
            if item.get('largest_component',False):
                from scipy.ndimage import label
                labels,count=label(mask[t]);sizes=np.bincount(labels.ravel());sizes[0]=0
                if count:mask[t]=labels==int(np.argmax(sizes))
            yy,xx=np.nonzero(mask[t])
            if len(xx)<50:raise ValueError('Insufficient isolated appearance '+eid)
            box=[int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)]
            if 'crop_uv' in item:
                H,W=a['depth'].shape[1:];box=np.round(np.asarray(item['crop_uv'])*[W/480,H/480,W/480,H/480]).astype(int).tolist()
            image=(a['rgb'][t]*255).astype('uint8');cut=image[box[1]:box[3],box[0]:box[2]].copy();mm=mask[t,box[1]:box[3],box[0]:box[2]]
            cut[~mm]=[235,235,235]
            cut=Image.fromarray(cut);factor=min(600/cut.width,650/cut.height);cut=cut.resize((round(cut.width*factor),round(cut.height*factor)),Image.Resampling.LANCZOS);canvas=Image.new('RGB',(720,720),(235,235,235));canvas.paste(cut,((720-cut.width)//2,(720-cut.height)//2));canvas.save(dest)
            provenance=dict(frame=t,source_crop_box=box,background_removed=True,exclusive_masks=item.get('exclude_masks',[]),independently_normalized=True)
        else:
            t=item.get('frame',0);rgb=(a['rgb'][t]*255).astype('uint8')
            if 'patch_uv' in item:
                x,y,r=item['patch_uv'];H,W=a['depth'].shape[1:];x=int(x*W/480);y=int(y*H/480);r=max(2,int(r*W/480))
            else:
                mask=allmasks[eid][t];dist=distance_transform_edt(np.pad(mask,1))[1:-1,1:-1];y,x=np.unravel_index(np.argmax(dist),dist.shape);r=max(1,min(22,int(dist[y,x]*.55),x,y,mask.shape[1]-1-x,mask.shape[0]-1-y))
            box=[int(x-r),int(y-r),int(x+r),int(y+r)];Image.fromarray(rgb).crop(box).resize((720,720)).save(dest)
            provenance=dict(frame=t,source_crop_box=box,strict_interior_material_only=True)
        items.append(dict(entity=eid,role=kind,file=reference(dest),**provenance))
    prompt=spec['prompt'];(p/'prompt.txt').write_text(prompt)
    board=Image.new('RGB',(min(3,len(items))*240,((len(items)+2)//3)*264),(28,32,38));draw=ImageDraw.Draw(board)
    for j,item in enumerate(items):
        im=Image.open(verify(item['file'])).resize((240,240));x=j%3*240;y=j//3*264;board.paste(im,(x,y+24));draw.text((x+4,y+4),f'Image {j+1} {item["entity"]}',fill='white')
    board.save(p/'appearance_contact.jpg')
    source_fps=float(1/np.median(np.diff(a['times_s'])))
    evidence=dict(review_policy='agent_review_v1',agent_decision=reference(p/'agent_decision.json'),agent_review_packet=reference(p/'agent_review_packet.json')) if agent_flow else dict(action_preservation=reference(p/'action_preservation.json'),foreground_exclusion=reference(p/'foreground_exclusion.json'))
    write_json(p/'manifest.json',dict(schema='scene_baseline.seedance_package.v18' if agent_flow else 'scene_baseline.seedance_package.v17',scene=reference(a0.scene),**evidence,**semantic_evidence,source_run=reference(run/'run.json'),reference_video=reference(p/'white_model_reference.mp4'),references=items,prompt=reference(p/'prompt.txt'),model='seedance-2.5',seed=40124,duration_s=duration,fps=24,width=720,height=720,no_source_rgb_video=True,no_source_full_frame_image=True,no_first_frame_image=True,timing_adapter=dict(source_frames=len(raw),source_fps=source_fps,source_duration_s=len(raw)/source_fps,output_frames=output_frames,output_fps=24,output_endpoint_span_s=(output_frames-1)/24,output_container_duration_s=output_frames/24,source_indices=idx.tolist(),reason='Endpoint-inclusive reference spans the declared shot duration between first and last presentation timestamps'),provider_params=dict(resolution='720p',ratio='adaptive',duration=-1,seed=40124,generate_audio=False,watermark=False)))
    print('PACKAGED',p,flush=True)


if __name__=='__main__':main()
