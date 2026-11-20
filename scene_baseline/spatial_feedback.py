"""Full-clip visual feedback for agent hypotheses; never conditioning media."""
import argparse
import numpy as np
from PIL import Image, ImageDraw
import imageio.v2 as iio
from .scene import load_scene
from .storage import new_run, reference, write_json
from .temporal_occupancy import project


def dashed(draw, box, color):
    x0,y0,x1,y1=box
    for y in (y0,y1):
        for x in np.arange(x0,x1,9):draw.line((x,y,min(x+5,x1),y),fill=color,width=2)
    for x in (x0,x1):
        for y in np.arange(y0,y1,9):draw.line((x,y,x,min(y+5,y1)),fill=color,width=2)


def render(scene_path, out):
    scene,_,a=load_scene(scene_path);p=new_run(out);n,H,W=a['depth'].shape
    width=320;scale=width/W;margin=round(width*.32)
    panel_height = round(H*scale)+2*margin+30
    frames=[];records={}
    for e in scene['entities']:
        note=e.get('initialization',{})
        if not note.get('temporal_occupancy'):continue
        records[e['id']]=dict(hypotheses=note['spatial_hypotheses'],trajectory=note['temporal_occupancy'],lift=note['spatial_lift'])
    for t in range(n):
        image=Image.new('RGB',(width+2*margin,panel_height+panel_height%2),(29,33,39));d=ImageDraw.Draw(image)
        rgb=Image.fromarray(np.clip(a['rgb'][t]*255,0,255).astype('uint8')).resize((width,round(H*scale)))
        image.paste(rgb,(margin,margin+30))
        d.rectangle((margin,margin+30,margin+width,margin+30+round(H*scale)),outline='white')
        d.text((8,7),f'f{t}: cyan hypothesis / red reprojection; gray = offscreen',fill='white')
        shift=np.array([margin,margin+30])
        for e in scene['entities']:
            if e['id'] not in records:continue
            record=records[e['id']];trajectory=record['trajectory']
            if 'boxes_uv' in trajectory:
                box=np.array(trajectory['boxes_uv'][t]).reshape(2,2)*scale+shift
                dashed(d,box.ravel(),(30,230,235))
                from .geometry import scene_parts
                parts=[part for part in scene_parts(scene,t) if part['entity_id']==e['id']]
                from itertools import product
                corners=np.array(list(product([-.5,.5],repeat=3)))
                for part in parts:
                    matrix=np.asarray(part['canonical_to_world']);world=corners@matrix[:3,:3].T+matrix[:3,3]
                    single={k:v[t:t+1] for k,v in a.items() if k in ('K','c2w')}
                    uv=project(world[None],single)[0]*scale+shift
                    lo,hi=uv.min(0),uv.max(0);d.rectangle(tuple(np.r_[lo,hi]),outline=(255,90,75),width=2)
            else:
                from .temporal_occupancy import body_landmarks
                deformation=e['deformation']
                body=body_landmarks(deformation['body_height'],np.asarray(deformation['joint_angles']))
                root=np.asarray(e['entity_to_world'])
                world=np.einsum('nij,npj->npi',root[:,:3,:3],body)+root[:,None,:3,3]
                current_projection=project(world,a)
                for values,color in [(trajectory['landmarks_uv'],(30,230,235)),(current_projection,(255,90,75))]:
                    uv=np.asarray(values[t])*scale+shift
                    d.line([tuple(x) for x in uv],fill=color,width=2)
                    for x,y in uv:d.ellipse((x-3,y-3,x+3,y+3),fill=color)
        frames.append(np.asarray(image))
    fps=1/np.median(np.diff(a['times_s']))
    iio.mimwrite(p/'overlay.mp4',frames,fps=fps,codec='libx264',macro_block_size=1,quality=8)
    selected=np.unique(np.linspace(0,n-1,min(n,7)).round().astype(int))
    Image.fromarray(np.concatenate([frames[t] for t in selected],axis=0)).save(p/'contact.jpg')
    write_json(p/'feedback.json',dict(scene=reference(scene_path),entities=records,
        meaning='Cyan is inferred full occupancy/pose, red is joint 3D reprojection. Both can extend outside the source image; neither is hidden ground truth.',
        automatic_acceptance=False))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--scene',required=True);ap.add_argument('--out',required=True);args=ap.parse_args()
    render(args.scene,args.out)
