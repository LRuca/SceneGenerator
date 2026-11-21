"""Render pure conditioning videos separately from annotated review panels."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
import imageio.v2 as iio
from scene_baseline.scene import load_scene
from scene_baseline.geometry import scene_parts,mesh_preview,render_parts
from .lighting_proxy import render as lit_render
from scene_baseline.storage import new_run,reference,verify,read_json,write_json


def facing_review_frames(scene, n):
    frames = {}
    for entity in scene['entities']:
        facing = entity.get('initialization', {}).get('facing', {})
        references = facing.get('reference_frames', [])
        if not references:
            continue
        group = [entity['id'], *facing.get('review_with', [])]
        delta = max(1, n//8)
        picks = set(int(np.clip(t + d, 0, n - 1)) for t in references for d in (-delta, 0, delta))
        for t in picks:
            frames.setdefault(t, []).append(group)
    return frames


def facing_review_crop(rgb, identity, labels, parts, observed, group, t):
    h, w = labels.shape
    visible_ids = [j for j, part in enumerate(parts) if part['entity_id'] in group]
    source = Image.fromarray(observed.astype(np.uint8)).resize((w, h), Image.Resampling.NEAREST)
    yy, xx = np.nonzero(np.asarray(source) | np.isin(labels, visible_ids))
    if not len(xx):
        return None
    padding = max(8, round(max(np.ptp(xx), np.ptp(yy)) * .15))
    box = (max(0, xx.min()-padding), max(0, yy.min()-padding),
           min(w, xx.max()+padding+1), min(h, yy.max()+padding+1))
    row = Image.new('RGB', (640, 216), (23, 29, 36))
    draw = ImageDraw.Draw(row)
    for j, (image, name) in enumerate([(rgb, 'Source'), (identity, 'Proxy')]):
        crop = Image.fromarray(image).crop(box)
        factor = min(312/crop.width, 188/crop.height)
        crop = crop.resize((max(1, round(crop.width*factor)), max(1, round(crop.height*factor))), Image.Resampling.BICUBIC)
        row.paste(crop, (320*j+(320-crop.width)//2, 24))
        draw.text((320*j+6, 5), f'{name} f{t} | {", ".join(group)}', fill='white')
    return row


def perspective_pixels(references, K, c2w, labels):
    """Project world outlines, leaving every solid pixel to its depth owner."""
    h, w = labels.shape
    mask = Image.new('1', (w, h))
    draw = ImageDraw.Draw(mask)
    camera = np.linalg.inv(c2w)
    for ref in references:
        outline = np.asarray(ref['outline'])
        xyz = outline @ camera[:3, :3].T + camera[:3, 3]
        for start, end in zip(xyz, np.roll(xyz, -1, axis=0)):
            if min(start[2], end[2]) <= 1e-6:
                continue
            projected = np.stack([start, end]) @ K.T
            points = projected[:, :2] / projected[:, 2:]
            draw.line([tuple(point) for point in points], fill=1)
    return np.asarray(mask) & (labels < 0)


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
    facing_frames = facing_review_frames(s, n)
    facing_rows = []
    if facing_frames:
        with np.load(verify(read_json(verify(s['masks_manifest']))['data'])) as z:
            masks = z['masks']
            mask_index = {eid: i for i, eid in enumerate(z['ids'].tolist())}
    for t in frames:
        parts=scene_parts(s,int(t));camera=a['c2w'][t]
        pure=lit_render(parts,K[t],camera,h,w,s['ground_normal'],light_right=a['c2w'][0,:3,0])
        identity=lit_render(parts,K[t],camera,h,w,s['ground_normal'],colors,light_right=a['c2w'][0,:3,0],materials=materials)
        depth,labels=render_parts(parts,K[t],camera,h,w)
        if s.get('perspective_references'):
            guides = perspective_pixels(s['perspective_references'], K[t], camera, labels)
            pure[guides] = identity[guides] = [116, 122, 132]
        pix={e['id']:int(sum(np.count_nonzero(labels==j) for j,part in enumerate(parts) if part['entity_id']==e['id'])) for e in s['entities']}
        diagnostics.append(dict(frame=int(t),visible_pixels=pix))
        rgb=np.asarray(Image.fromarray((a['rgb'][t]*255).astype('uint8')).resize((w,h)))
        for group in facing_frames.get(t, []):
            observed = masks[[mask_index[eid] for eid in group if eid in mask_index], t].any(axis=0)
            crop = facing_review_crop(rgb, identity, labels, parts, observed, group, t)
            if crop is not None:
                facing_rows.append(crop)
        panel=Image.new('RGB',(w*3,h+24),(23,29,36));d=ImageDraw.Draw(panel)
        for j,(im,label) in enumerate([(rgb,'RGB'),(pure,'Box/hinge proxy'),(identity,'Identity proxy')]):
            panel.paste(Image.fromarray(im),(w*j,24));d.text((w*j+5,4),f'{label} f{t}',fill='white')
        panels.append(np.asarray(panel));white.append(pure);colored.append(identity)
    fps=1/np.median(np.diff(a['times_s']))
    if not args.keyframes:
        for name,video in [('white',white),('identity',colored),('comparison',panels)]:
            iio.mimwrite(p/(name+'.mp4'),video,fps=fps,codec='libx264',macro_block_size=1,quality=8,
                         pixelformat='yuv420p' if w%2==0 and h%2==0 else 'yuv444p')
    picks=np.unique(np.linspace(0,len(panels)-1,min(7,len(panels))).round().astype(int))
    Image.fromarray(np.concatenate([panels[t] for t in picks],axis=0)).save(p/'contact.jpg')
    if facing_rows:
        Image.fromarray(np.concatenate([np.asarray(row) for row in facing_rows])).save(p/'facing_contact.jpg')
    transition_report = Path(args.scene).with_name('visibility_report.json')
    if not args.keyframes and transition_report.is_file():
        report = read_json(transition_report)
        flagged = []
        automatic = [event for event in report['transitions'] if event.get('evidence_source') == 'reviewed_mask']
        for event in automatic:
            rows = event.get('frames', [])
            endpoints = rows[:2] if event['transition'] == 'reappearance' else rows[-2:]
            flagged.extend(row['frame'] for row in endpoints)
        flagged.extend(t for item in report.get('review', []) for t in (item['frames'][0], item['frames'][-1]))
        for event in report['transitions']:
            rows = event.get('frames', [])
            if rows and event not in automatic:
                endpoints = rows[:2] if event['transition'] == 'reappearance' else rows[-2:]
                flagged.extend(row['frame'] for row in endpoints)
        focus = sorted(list(dict.fromkeys(flagged))[:8])
        if focus:
            Image.fromarray(np.concatenate([panels[t] for t in focus], axis=0)).save(p/'visibility_contact.jpg')
    write_json(p/'render_review.json',dict(scene=reference(args.scene),frames=diagnostics,colors=colors,materials=materials,style_policy=POLICY if styles else 'legacy_motion_palette',automatic_acceptance=False,conditioning_video_contains_annotations=False,perspective_reference_ids=[r['id'] for r in s.get('perspective_references',[])],source_fps=float(fps),source_duration_s=float(a['times_s'][-1]-a['times_s'][0]+1/fps),source_times_s=a['times_s'].tolist()))
    print('RENDERED',p,flush=True)


if __name__=='__main__':main()
