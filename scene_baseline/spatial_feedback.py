"""Full-clip visual feedback for agent hypotheses; never conditioning media."""
import argparse
from itertools import product
import numpy as np
from PIL import Image, ImageDraw
import imageio.v2 as iio
from .scene import load_scene
from .geometry import scene_parts
from .storage import new_run, reference, write_json
from .temporal_occupancy import project


def dashed(draw, box, color):
    x0,y0,x1,y1=box
    for y in (y0,y1):
        for x in np.arange(x0,x1,9):draw.line((x,y,min(x+5,x1),y),fill=color,width=2)
    for x in (x0,x1):
        for y in np.arange(y0,y1,9):draw.line((x,y,x,min(y+5,y1)),fill=color,width=2)


def project_box_axis(entity, frame, dimensions, camera, front):
    """Project the proxy's signed front axis or its unsigned longest axis."""
    axis = 'xyz'.index(front[1]) if front else int(np.argmax(dimensions))
    sign = -1 if front and front[0] == '-' else 1
    local = np.zeros(3)
    local[axis] = sign * dimensions[axis] / 2
    transform = np.asarray(entity['entity_to_world'][frame])
    direction = transform[:3, :3] @ local
    center = transform[:3, 3]
    world = np.array([center - direction, center + direction])
    camera_to_world = camera['c2w'][0]
    if np.any((world - camera_to_world[:3, 3]) @ camera_to_world[:3, 2] <= 0):
        return None
    return project(world[None], camera)[0]


def envelope_dimensions(entity, corners):
    vertices = []
    for part in entity['parts']:
        matrix = np.asarray(part['canonical_to_entity'])
        vertices.append(corners @ matrix[:3, :3].T + matrix[:3, 3])
    return np.ptp(np.concatenate(vertices), axis=0)


def draw_pose_axis(draw, entity, record, frame, camera, scale, shift, image_hw):
    pose = record['lift']['rigid_pose']
    front_axis = pose.get('front_axis')
    points = pose.get('source_points_uv', {}).get(str(frame))
    if points:
        source_points = (np.asarray(points) * np.flip(image_hw) - .5) * scale + shift
        for x, y in source_points:
            draw.ellipse((x-2, y-2, x+2, y+2), fill=(30,230,235))
    axis = project_box_axis(entity, frame, record['dimensions'], camera, front_axis)
    if axis is None:
        return
    key = frame in pose['keyframes']
    sources = pose.get('orientation_source')
    status = sources[frame] if sources else ('source_key' if key else 'unknown')
    axis = axis * scale + shift
    color = (255, 215, 76) if key else (220, 191, 106)
    draw.line([tuple(point) for point in axis], fill=color, width=3)
    for j, (x, y) in enumerate(axis):
        front = j == 1 and front_axis
        draw.ellipse((x-3, y-3, x+3, y+3), fill='white' if front else color)
    draw.text(tuple(axis.mean(0) + [4,-12]), f"{entity['id']} {status}", fill=color)


def get_pose_review_frames(entity, pose):
    rotations = np.asarray(entity['entity_to_world'])[:, :3, :3]
    keys = pose['keyframes']
    source = pose.get('orientation_source', [])
    transitions = [
        (np.trace(rotations[left].T @ rotations[right]), (left + right) // 2)
        for left, right in zip(keys, keys[1:])
        if right - left > 1 and source[left + 1:right]
        and all(status == 'interpolated' for status in source[left + 1:right])
    ]
    return sorted(keys + ([min(transitions)[1]] if transitions else []))


def render(scene_path, out):
    scene,_,a=load_scene(scene_path);p=new_run(out);n,H,W=a['depth'].shape
    width=320;scale=width/W;margin=round(width*.32)
    panel_height = round(H*scale)+2*margin+30
    frames=[];records={};pose_frames=set()
    corners=np.array(list(product([-.5,.5],repeat=3)))
    for e in scene['entities']:
        note=e.get('initialization',{})
        if not note.get('temporal_occupancy'):continue
        records[e['id']]=dict(hypotheses=note['spatial_hypotheses'],trajectory=note['temporal_occupancy'],lift=note['spatial_lift'])
        pose = note['spatial_lift'].get('rigid_pose')
        if pose:
            keys = get_pose_review_frames(e, pose)
            records[e['id']]['pose_review_frames'] = keys
            records[e['id']]['dimensions'] = envelope_dimensions(e, corners).tolist()
            pose_frames.update(keys)
    for t in range(n):
        image=Image.new('RGB',(width+2*margin,panel_height+panel_height%2),(29,33,39));d=ImageDraw.Draw(image)
        rgb=Image.fromarray(np.clip(a['rgb'][t]*255,0,255).astype('uint8')).resize((width,round(H*scale)))
        image.paste(rgb,(margin,margin+30))
        d.rectangle((margin,margin+30,margin+width,margin+30+round(H*scale)),outline='white')
        d.text((8,7),f'f{t}: cyan hypothesis / red reprojection; gray = offscreen',fill='white')
        shift=np.array([margin,margin+30])
        parts_by_entity = None
        single = {k:v[t:t+1] for k,v in a.items() if k in ('K','c2w')}
        for e in scene['entities']:
            if e['id'] not in records:continue
            record=records[e['id']];trajectory=record['trajectory']
            if 'boxes_uv' in trajectory:
                box=np.array(trajectory['boxes_uv'][t]).reshape(2,2)*scale+shift
                dashed(d,box.ravel(),(30,230,235))
                if parts_by_entity is None:
                    parts_by_entity = {}
                    for part in scene_parts(scene, t):
                        parts_by_entity.setdefault(part['entity_id'], []).append(part)
                parts = parts_by_entity.get(e['id'], [])
                for part in parts:
                    if part['kind'] == 'cage':
                        world = np.asarray(part['vertices'])
                    else:
                        matrix = np.asarray(part['canonical_to_world'])
                        world = corners @ matrix[:3,:3].T + matrix[:3,3]
                    uv=project(world[None],single)[0]*scale+shift
                    lo,hi=uv.min(0),uv.max(0);d.rectangle(tuple(np.r_[lo,hi]),outline=(255,90,75),width=2)
                if record['lift'].get('rigid_pose') and parts:
                    draw_pose_axis(d, e, record, t, single, scale, shift, (H, W))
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
    selected=sorted(pose_frames) if pose_frames else np.unique(np.linspace(0,n-1,min(n,7)).round().astype(int))
    Image.fromarray(np.concatenate([frames[t] for t in selected],axis=0)).save(p/'contact.jpg')
    write_json(p/'feedback.json',dict(scene=reference(scene_path),entities=records,
        meaning='Cyan is inferred full occupancy/pose, red is joint 3D reprojection. Yellow is the final projected box axis; a white tip marks a declared front. Geometry may extend outside the source image.',
        automatic_acceptance=False))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--scene',required=True);ap.add_argument('--out',required=True);args=ap.parse_args()
    render(args.scene,args.out)
