"""Fixed, synchronized diagnostic views of the source-bound proxy."""
import numpy as np
from PIL import Image, ImageDraw
import imageio.v2 as imageio

from .geometry import part_mesh, render_parts, scene_parts
from .scene import load_scene
from .storage import new_run, reference, write_json
from . import spline_box


def export(scene_path, phases, out, comparison_scene=None):
    scene, _, bundle = load_scene(scene_path)
    subjects = {event['subject'] for _, event in phases}
    obstacles = {event['object'] for _, event in phases}
    ids = subjects | obstacles
    up = np.asarray(scene['ground_normal'], dtype=float)
    up = up / np.linalg.norm(up)
    forward = bundle['c2w'][0, :3, 2].copy()
    forward -= (forward @ up)*up
    if np.linalg.norm(forward) < 1e-6:
        forward = np.eye(3)[np.abs(up).argmin()]
        forward -= (forward @ up)*up
    forward /= np.linalg.norm(forward)
    # Align the fixed views with the first reviewed obstacle's travel axis.
    event = phases[0][1]
    obstacle = next(entity for entity in scene['entities'] if entity['id'] == event['object'])
    pose = np.asarray(obstacle['entity_to_world'][0])
    travel = pose[:3, 'xyz'.index(event['axis'][-1])]
    travel = travel - (travel @ up)*up
    if np.linalg.norm(travel) > 1e-6:
        forward = travel / np.linalg.norm(travel)
        if event['axis'].startswith('-'):
            forward = -forward
    right = np.cross(up, forward)
    width, height = 360, 220

    def frames_for(candidate):
        return [[(part['entity_id'], *part_mesh(part)[:2])
                 for part in scene_parts(candidate, t) if part['entity_id'] in ids]
                for t in range(len(bundle['rgb']))]

    frames = frames_for(scene)
    marks = {eid: entity['deformation'].get('landmarks', {})
             for entity in scene['entities'] if (eid := entity['id']) in subjects
             and entity.get('deformation', {}).get('schema') == spline_box.SCHEMA}
    tracks = {}
    for t, frame in enumerate(frames):
        for eid, vertices, _ in frame:
            if eid in marks:
                centers = vertices.reshape(-1,4,3).mean(1)
                tracks.setdefault(eid, []).append((t,centers))
    h, w = bundle['depth'].shape[1:]
    source_width = width
    source_height = round(h*source_width/w)
    if source_height > height-26:
        source_height = height-26
        source_width = round(w*source_height/h)
    transform = np.array([[source_width/w,0,(source_width/w-1)/2],
                          [0,source_height/h,(source_height/h-1)/2],[0,0,1.]])
    baseline = frames_for(load_scene(comparison_scene)[0]) if comparison_scene else []
    # Include fitted motion when it extends beyond the initial projection.
    points = np.concatenate([vertices for frame in (baseline + frames) for _, vertices, _ in frame])
    entity_colors = {eid: ['#c185ed','#70bdff','#f9ae63'][i%3] for i,eid in enumerate(sorted(subjects))}
    views = [('Top | horizontal route', np.stack((forward,right),1), up),
             ('Side | travel and height', np.stack((forward,-up),1), right)]
    out = new_run(out)
    focus_frames = sorted({t for _,event in phases for c in event['crossings']
                           for t in (c['frames'][0],sum(c['frames'])//2,c['frames'][1])})
    focus_frames = focus_frames[:6] if len(focus_frames)<=6 else [focus_frames[i] for i in
                  np.linspace(0,len(focus_frames)-1,6).round().astype(int)]
    layout = []
    for label, basis, depth in views:
        q = points @ basis
        lo, hi = q.min(0), q.max(0)
        scale = min((width-22)/max(hi[0]-lo[0],1e-6), (height-42)/max(hi[1]-lo[1],1e-6))
        shift = np.array([width/2,(height+20)/2]) - (lo+hi)*scale/2
        layout.append((label,basis,depth,scale,shift))

    def panel(t, frame, view):
        label,basis,depth,scale,shift = view
        im = Image.new('RGB',(width,height),'#19232d')
        draw = ImageDraw.Draw(im)
        polygons = []
        for eid,vertices,faces in frame:
            xy = vertices @ basis * scale + shift
            z = vertices @ depth
            for face in faces:
                polygons.append((z[face].mean(),xy[face],entity_colors.get(eid,'#829da3')))
        for _,triangle,color in sorted(polygons,key=lambda item:item[0]):
            draw.polygon([tuple(point) for point in triangle],fill=color)
        if label.startswith('Top'):
            for eid, history in tracks.items():
                trail = [centers[-1] for i, centers in history if i <= t]
                if len(trail) > 1:
                    trail = np.asarray(trail) @ basis * scale + shift
                    draw.line([tuple(point) for point in trail], fill='#e0b8ff',width=1)
                for i, centers in history:
                    if i != t:
                        continue
                    for name, landmark in marks[eid].items():
                        point = centers[round(landmark['station']*(len(centers)-1))] @ basis * scale + shift
                        px, py = point
                        draw.ellipse((px-2,py-2,px+2,py+2),fill='white')
                        draw.text((px+2,py+4),name,fill='white')
        draw.text((9,8),label,fill='white')
        return im

    rows = []
    times = bundle['times_s']
    with imageio.get_writer(out/'views.mp4',fps=1/np.median(np.diff(times)) if len(times)>1 else 12,
                             codec='libx264',pixelformat='yuv420p',macro_block_size=1) as writer:
        for t, frame in enumerate(frames):
            row = Image.new('RGB',(4*width,height),'#19232d')
            image = Image.fromarray((bundle['rgb'][t]*255).clip(0,255).astype(np.uint8))
            image.thumbnail((width,height-26))
            row.paste(image,((width-image.width)//2,24))
            ImageDraw.Draw(row).text((9,8),f'Source | frame {t:02d}',fill='white')
            parts = [part for part in scene_parts(scene,t) if part['entity_id'] in ids]
            _, labels = render_parts(parts,transform@bundle['K'][t],bundle['c2w'][t],source_height,source_width)
            rendered = np.full((source_height,source_width,3), [25,35,45],dtype='uint8')
            from PIL.ImageColor import getrgb
            for j, part in enumerate(parts):
                rendered[labels==j] = getrgb(entity_colors.get(part['entity_id'],'#829da3'))
            row.paste(Image.fromarray(rendered),(width+(width-source_width)//2,24))
            ImageDraw.Draw(row).text((width+9,8),'Proxy | source camera',fill='white')
            for i,view in enumerate(layout,2):
                row.paste(panel(t,frame,view),(i*width,0))
            writer.append_data(np.asarray(row))
            if t in focus_frames:
                rows.append(row)
    sheet = Image.new('RGB',(4*width,height*len(rows)))
    for i,row in enumerate(rows):
        sheet.paste(row,(0,i*height))
    sheet.save(out/'contact.jpg',quality=90)
    write_json(out/'manifest.json',dict(scene=reference(scene_path),
        comparison_scene=reference(comparison_scene) if comparison_scene else None,
        frames=focus_frames, panels=['source','source_camera_proxy','top','side'], provenance='Top and side are virtual views of the fitted proxy, not additional source cameras.'))
