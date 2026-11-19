"""Render pure conditioning videos separately from annotated review panels."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
import imageio.v2 as iio
from scene_baseline.scene import load_scene
from scene_baseline.geometry import scene_parts,mesh_preview,render_parts
from .lighting_proxy import render as lit_render
from scene_baseline.storage import new_run,reference,write_json


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--scene',required=True);ap.add_argument('--out',required=True);ap.add_argument('--width',type=int,default=256);ap.add_argument('--keyframes',action='store_true');args=ap.parse_args()
    s,m,a=load_scene(args.scene);p=new_run(args.out);n,H,W=a['depth'].shape;w=args.width;h=round(w*H/W)
    A=np.array([[w/W,0,(w/W-1)/2],[0,h/H,(h/H-1)/2],[0,0,1.]])
    K=A@a['K'];frames=sorted(set(np.linspace(0,n-1,7).round().astype(int))) if args.keyframes else range(n)
    palette=[[245,190,50],[50,130,240],[220,80,70],[60,190,120]];colors={};idx=0
    for e in s['entities']:
        if e['motion']!='static':colors[e['id']]=palette[idx%len(palette)];idx+=1
        else:colors[e['id']]=[205,205,205]
        if e['id']=='water':colors[e['id']]=[65,85,105]
        if e['id']=='pier':colors[e['id']]=[235,235,235]
    from .semantic_style import resolve,POLICY
    styles=resolve(s['entities']);materials=None
    if styles:
        if set(styles)!={e['id'] for e in s['entities']}:raise ValueError('Declare semantic style for every entity in a styled scene')
        colors={eid:style['albedo'] for eid,style in styles.items()}
        materials={eid:style['material'] for eid,style in styles.items()}
        write_json(p/'semantic_legend.json',dict(policy=POLICY,entities=styles,
            meaning='Scene-joint hues distinguish salient identities; support/background are neutral. Saturation/lightness expresses role, broad highlight expresses material. Agent may declare a hue. No source textures or measured PBR.',
            motion_determines_color=False))
        board=Image.new('RGB',(720,70*len(styles)+30),(28,32,38));draw=ImageDraw.Draw(board)
        for j,(eid,style) in enumerate(styles.items()):
            y=20+j*70;draw.rectangle((15,y,75,y+45),fill=tuple(style['albedo']))
            draw.text((90,y+4),f"{eid}: {style['role']} / {style['material']}",fill='white')
        board.save(p/'semantic_legend.jpg')
    white=[];colored=[];panels=[];diagnostics=[]
    for t in frames:
        parts=scene_parts(s,int(t));camera=a['c2w'][t]
        pure=lit_render(parts,K[t],camera,h,w,s['ground_normal'],light_right=a['c2w'][0,:3,0])
        identity=lit_render(parts,K[t],camera,h,w,s['ground_normal'],colors,light_right=a['c2w'][0,:3,0],materials=materials)
        depth,labels=render_parts(parts,K[t],camera,h,w)
        pix={e['id']:int(sum(np.count_nonzero(labels==j) for j,part in enumerate(parts) if part['entity_id']==e['id'])) for e in s['entities']}
        diagnostics.append(dict(frame=int(t),visible_pixels=pix))
        rgb=np.asarray(Image.fromarray((a['rgb'][t]*255).astype('uint8')).resize((w,h)))
        panel=Image.new('RGB',(w*3,h+24),(23,29,36));d=ImageDraw.Draw(panel)
        for j,(im,label) in enumerate([(rgb,'RGB'),(pure,'Box/hinge proxy'),(identity,'Identity proxy')]):
            panel.paste(Image.fromarray(im),(w*j,24));d.text((w*j+5,4),f'{label} f{t}',fill='white')
        panels.append(np.asarray(panel));white.append(pure);colored.append(identity)
    fps=1/np.median(np.diff(a['times_s']))
    if not args.keyframes:
        for name,video in [('white',white),('identity',colored),('comparison',panels)]:
            iio.mimwrite(p/(name+'.mp4'),video,fps=fps,codec='libx264',macro_block_size=1,quality=8)
    picks=np.unique(np.linspace(0,len(panels)-1,min(7,len(panels))).round().astype(int))
    Image.fromarray(np.concatenate([panels[t] for t in picks],axis=0)).save(p/'contact.jpg')
    write_json(p/'render_review.json',dict(scene=reference(args.scene),frames=diagnostics,colors=colors,materials=materials,style_policy=POLICY if styles else 'legacy_motion_palette',automatic_acceptance=False,conditioning_video_contains_annotations=False,source_fps=float(fps),source_duration_s=float(a['times_s'][-1]-a['times_s'][0]+1/fps),source_times_s=a['times_s'].tolist()))
    print('RENDERED',p,flush=True)


if __name__=='__main__':main()
