"""Fixed, synchronized diagnostic views of the source-bound proxy."""
from contextlib import nullcontext

import numpy as np
from PIL import Image, ImageDraw
import imageio.v2 as imageio

from .geometry import part_mesh, render_parts, scene_parts
from .scene import load_scene
from .storage import new_run, reference, write_json
from . import spline_box


def export(scene_path, phases, out, comparison_scene=None, *, subjects=(), obstacles=(),
           focus=(), video=True, label_members=False):
    scene, _, bundle = load_scene(scene_path)
    subjects = set(subjects) | {event['subject'] for _, event in phases}
    obstacles = set(obstacles) | {event['object'] for _, event in phases}
    ids = subjects | obstacles
    up = np.asarray(scene['ground_normal'], dtype=float)
    up = up / np.linalg.norm(up)
    forward = bundle['c2w'][0, :3, 2].copy()
    forward -= (forward @ up)*up
    if np.linalg.norm(forward) < 1e-6:
        forward = np.eye(3)[np.abs(up).argmin()]
        forward -= (forward @ up)*up
    forward /= np.linalg.norm(forward)
    reference_scene = load_scene(comparison_scene)[0] if comparison_scene else scene
    if phases:
        event = phases[0][1]
        obstacle = next(entity for entity in scene['entities'] if entity['id'] == event['object'])
        pose = np.asarray(obstacle['entity_to_world'][0])
        travel = pose[:3, 'xyz'.index(event['axis'][-1])]
        if event['axis'].startswith('-'):
            travel = -travel
    else:
        travel = np.zeros(3)
        for entity in reference_scene['entities']:
            if entity['id'] not in subjects or entity['motion'] == 'static':
                continue
            root = np.asarray(entity['entity_to_world'])[np.asarray(entity['renderable']), :3, 3]
            if len(root) < 2:
                continue
            delta = root[-1] - root[0]
            if np.linalg.norm(delta) > np.linalg.norm(travel):
                travel = delta
    travel = travel - (travel @ up)*up
    if np.linalg.norm(travel) > 1e-6:
        forward = travel / np.linalg.norm(travel)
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
    baseline = frames_for(reference_scene) if comparison_scene else []
    # Include fitted motion when it extends beyond the initial projection.
    vertices = [vertices for frame in (baseline + frames) for _, vertices, _ in frame]
    if not vertices:
        return None
    points = np.concatenate(vertices)
    palette = ['#c185ed', '#70bdff', '#f9ae63', '#7de3b4', '#f08f98', '#ead676']
    entity_colors = {eid: palette[i % len(palette)] for i, eid in enumerate(sorted(subjects - obstacles))}
    entity_colors.update({eid: '#829da3' for eid in obstacles - subjects})
    entity_colors.update({eid: '#ae9dc2' for eid in obstacles & subjects})
    views = [('Top | horizontal route', np.stack((forward,right),1), up),
             ('Side | travel and height', np.stack((forward,-up),1), right)]
    out = new_run(out)
    events = [t for _, event in phases for c in event['crossings']
              for t in (c['frames'][0], sum(c['frames']) // 2, c['frames'][1])]
    focus_frames = list(dict.fromkeys(t for t in [*focus, *events] if 0 <= t < len(frames)))[:6]
    if not focus_frames:
        focus_frames = np.linspace(0, len(frames) - 1, min(len(frames), 3)).round().astype(int).tolist()
    review_frames = focus_frames.copy()
    focus_frames.sort()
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
        if baseline:
            for eid, vertices, _ in baseline[t]:
                if eid not in subjects:
                    continue
                xy = vertices @ basis * scale + shift
                center = xy.mean(0)
                px, py = center
                draw.line((px-4, py, px+4, py), fill='white')
                draw.line((px, py-4, px, py+4), fill='white')
        for eid, history in tracks.items():
            if label.startswith('Top'):
                trail = [centers[len(centers)//2] for i, centers in history if i <= t]
                if len(trail) > 1:
                    trail = np.asarray(trail) @ basis * scale + shift
                    draw.line([tuple(point) for point in trail], fill='#e0b8ff',width=1)
            for i, centers in history:
                if i != t:
                    continue
                axis = centers @ basis * scale + shift
                draw.line([tuple(point) for point in axis], fill='#e0b8ff', width=1)
                if not label.startswith('Top'):
                    continue
                for name, landmark in marks[eid].items():
                    px, py = axis[round(landmark['station']*(len(centers)-1))]
                    draw.ellipse((px-2,py-2,px+2,py+2),fill='white')
                    draw.text((px+2,py+4),name,fill='white')
        for eid in sorted(ids):
            vertices = [v for name, v, _ in frame if name == eid]
            if vertices:
                center = np.concatenate(vertices).mean(0) @ basis * scale + shift
                draw.text(tuple(center + [3, -17]), eid, fill=entity_colors.get(eid, '#829da3'))
        if label_members and label.startswith('Top'):
            for entity in scene['entities']:
                if entity['id'] not in obstacles or entity['motion'] != 'static':
                    continue
                pose = np.asarray(entity['entity_to_world'][0])
                for i, part in enumerate(entity['parts']):
                    if part['kind'] == 'terrain':
                        continue
                    center = (pose @ np.asarray(part['canonical_to_entity']))[:3, 3]
                    pixel = center @ basis * scale + shift
                    draw.text(tuple(pixel + [0, 5 + 12*(i % 2)]), part['id'], fill='#b3c8cc')
        draw.text((9,8),label + (' | + initial' if baseline else ''),fill='white')
        return im

    rows = []
    times = bundle['times_s']
    output = (imageio.get_writer(out/'views.mp4',fps=1/np.median(np.diff(times)) if len(times)>1 else 12,
                                codec='libx264',pixelformat='yuv420p',macro_block_size=1)
              if video else nullcontext())
    with output as writer:
        for t in range(len(frames)) if video else focus_frames:
            frame = frames[t]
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
            if writer:
                writer.append_data(np.asarray(row))
            if t in focus_frames:
                rows.append(row)
                row.save(out/f'frame_{t:04d}.jpg', quality=88)
    sheet = Image.new('RGB',(4*width,height*len(rows)))
    for i,row in enumerate(rows):
        sheet.paste(row,(0,i*height))
    sheet.save(out/'contact.jpg',quality=90)
    write_json(out/'manifest.json',dict(scene=reference(scene_path),
        comparison_scene=reference(comparison_scene) if comparison_scene else None,
        frames=focus_frames, review_frames=review_frames, video=video, basis=dict(up=up.tolist(), forward=forward.tolist()),
        view_maps={name: dict(basis=basis.tolist(), scale=float(scale), shift=shift.tolist(),
                             size=[width, height], offset=[column*width, 0])
                   for column, name, (_, basis, _, scale, shift) in zip((2, 3), ('top', 'side'), layout)},
        source_map=dict(size=[source_width, source_height], offset=[(width-source_width)//2, 24]),
        panels=['source','source_camera_proxy','top','side'], provenance='Top and side are virtual views of the fitted proxy, not additional source cameras.'))
    return out/'manifest.json'
