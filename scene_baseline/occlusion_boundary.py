"""Align moving occlusion edges to the source masks of both participants."""
import cv2
import numpy as np

from .geometry import render_parts, scene_parts


def mask_iou(predicted, observed):
    union = np.count_nonzero(predicted | observed)
    return np.count_nonzero(predicted & observed) / max(1, union)


def boundary_cost(front, back, target_front, target_back, axis, side):
    """Use only local scanlines where the revealed fragment is next to the blocker."""
    y, x = np.nonzero(target_back)
    start, end = ((y.min(), y.max()+1) if axis == 0 else (x.min(), x.max()+1))
    if axis == 1:
        front, back, target_front, target_back = [v.T for v in (front, back, target_front, target_back)]
    observed, projected = target_front[start:end], front[start:end]
    observed_rows = observed.any(1)
    if not observed_rows.any():
        return None
    pixels = np.arange(front.shape[1])
    if side < 0:
        pixels = pixels[::-1]
    edge = lambda shape: np.where(shape, pixels, -1).max(1)
    observed_edge, projected_edge = edge(observed), edge(projected)
    # Exclude scanlines where the two source silhouettes are clearly separated.
    nearby = target_back[start:end].any(1)
    other_edge = np.where(target_back[start:end], pixels, front.shape[1]).min(1)
    gap = other_edge-observed_edge
    valid = observed_rows & nearby & (gap <= max(2, round(.04*front.shape[1])))
    if not valid.any():
        return None
    distance = abs(observed_edge[valid]-projected_edge[valid])
    error = np.minimum(distance/max(2, .045*front.shape[1]), 2.).mean()
    own_iou = mask_iou(front, target_front)
    back_iou = mask_iou(back, target_back)
    return float((1-own_iou) + .65*(1-back_iou) + .5*error), own_iou, back_iou


def refine_blockers(scene, subject, event, arrays, intrinsics, height, width, masks, *, protected=None):
    """Fit a rigid blocker's local screen translation without weakening source support."""
    if event['cause'] != 'occluder' or subject['id'] not in masks:
        return []
    from .visibility_transition import SIDES, smooth_candidates

    axis, side = SIDES[event['side']]
    size = (width,height)[axis]
    margin = max(2, round(size*.04))
    shifts = np.arange(-margin, margin+1, max(1, margin//5))
    shifts = np.unique(np.r_[shifts,0])
    reports = []
    for blocker in scene['entities']:
        eid = blocker['id']
        if (eid not in (event.get('occluders') or [event.get('occluder')]) or eid not in masks
                or blocker['motion'] != 'rigid' or blocker.get('continuous_motion')):
            continue
        fixed = (protected or {}).get(eid, ())
        roots = np.asarray(blocker['entity_to_world'], float)
        baseline = roots.copy()
        contexts = []
        for sample in event['samples']:
            t = sample['frame']
            if (sample['visible_box'] is None or t in fixed or not blocker.get('exists',blocker['renderable'])[t]
                    or not subject.get('exists', subject['renderable'])[t]):
                continue
            observations = [cv2.resize(masks[name][t].astype('uint8'),(width,height),
                                       interpolation=cv2.INTER_NEAREST_EXACT).astype(bool)
                            for name in (eid,subject['id'])]
            if any(not mask.any() for mask in observations):
                continue
            camera, K = arrays['c2w'][t], intrinsics[t]
            part_depth = {}
            for part in scene_parts(scene,t):
                owner = part['entity_id']
                if owner == eid:
                    continue
                depth = part_depth.setdefault(owner, np.full((height,width),np.inf))
                rendered = render_parts([part],K,camera,height,width)[0]
                np.minimum(rendered,depth,out=depth)
            if subject['id'] not in part_depth:
                continue
            body = part_depth.pop(subject['id'])
            rest = np.minimum.reduce(list(part_depth.values())) if part_depth else np.full_like(body,np.inf)
            z = (roots[t,:3,3]-camera[:3,3]) @ camera[:3,2]
            if z <= 0:
                continue
            direction = camera[:3,axis]*z/K[axis,axis]
            if axis == 0 and "ground_normal" in scene:
                up = np.asarray(scene['ground_normal'])
                direction -= (direction@up)*up
            trials = []
            for shift in shifts:
                roots[t,:3,3] = baseline[t,:3,3]+shift*direction
                proposal = dict(blocker,entity_to_world=roots.tolist())
                front = render_parts(scene_parts(dict(entities=[proposal]),t),K,camera,height,width)[0]
                shown = (front<body) & (front<rest)
                revealed = (body<front) & (body<rest)
                score = boundary_cost(shown,revealed,*observations,axis,side)
                if score is None:
                    break
                trials.append(score)
            roots[t] = baseline[t]
            if len(trials) != len(shifts):
                continue
            zero = np.searchsorted(shifts,0)
            data = np.asarray(trials)
            costs = data[:,0] + .04*(shifts/margin)**2
            costs[(data[:,1] < data[zero,1]-.005) | (data[:,2] < data[zero,2]-.015)] = np.inf
            contexts.append((t,direction,data,costs))
        if len(contexts) < 2:
            continue
            # Keep unreviewed frames fixed, including missing samples inside a bracket.
        locked = np.where(shifts == 0, 0., np.inf)
        by_frame = {item[0]: item[3] for item in contexts}
        first, last = contexts[0][0]-1, contexts[-1][0]+1
        costs = [by_frame.get(t, locked) for t in range(first,last+1)]
        trajectory = smooth_candidates(costs,shifts,np.zeros(len(costs)),max(2,margin))
        selected = [trajectory[item[0]-first] for item in contexts]
        for (t,direction,data,_), shift in zip(contexts,selected):
            if shift == 0:
                continue
            zero = np.searchsorted(shifts,0)
            choice = np.searchsorted(shifts,shift)
            roots[t,:3,3] += shift*direction
            reports.append(dict(subject=subject['id'], occluder=eid, frame=int(t), shift_px=int(shift),
                                mask_iou_before=data[zero,1:].tolist(), mask_iou_after=data[choice,1:].tolist()))
        if np.any(selected):
            blocker['entity_to_world'] = roots.tolist()
    return reports


def fragment_cost(visible, observed, expected_box):
    from .event_review import visible_box_match

    if not visible.any():
        return 5., 0., False
    iou = mask_iou(visible, observed)
    pixels = np.argwhere(visible)[:, ::-1]
    h, w = visible.shape
    bounds = np.array([pixels.min(0),pixels.max(0)+1])/[w,h]
    box = np.asarray(expected_box).reshape(2,2)
    error = abs(bounds-box) / np.maximum(box[1]-box[0], .025)
    return float(1.-iou+.6*error.mean()), iou, visible_box_match(visible, expected_box)


def refine_fragments(scene, subject, event, arrays, intrinsics, height, width, masks, protected):
    """Refit a source-positive revealed fragment after fitting the blocker edge."""
    eid = subject['id']
    if event['cause'] != 'occluder' or eid not in masks or subject.get('continuous_motion'):
        return []
    if subject.get('deformation', {}).get('route'):
        return []
    from .visibility_transition import SIDES

    axis = SIDES[event['side']][0]
    size = np.array([width,height])
    radius = size*np.where(np.arange(2)==axis, .05, .11)
    offsets = np.stack(np.meshgrid(np.linspace(-1.,1.,9),np.linspace(-1.,1.,9)),axis=-1).reshape(-1,2)
    zero = np.flatnonzero((offsets==0).all(axis=1))[0]
    roots = np.asarray(subject['entity_to_world'],float)
    contexts = {}
    for sample in event['samples']:
        t, box = sample['frame'], sample['visible_box']
        if box is None or t in protected or not subject.get('exists',subject['renderable'])[t]:
            continue
        mask = cv2.resize(masks[eid][t].astype('uint8'),(width,height),
                          interpolation=cv2.INTER_NEAREST_EXACT).astype(bool)
        if not mask.any():
            continue
        camera,K = arrays['c2w'][t],intrinsics[t]
        foreground = [part for part in scene_parts(scene,t) if part['entity_id'] != eid]
        depth = render_parts(foreground,K,camera,height,width)[0]
        z = (roots[t,:3,3]-camera[:3,3])@camera[:3,2]
        if z <= 0:
            continue
        directions = camera[:3,:2]*(z*radius/K.diagonal()[:2])
        original = roots[t,:3,3].copy()
        trials = []
        for offset in offsets:
            roots[t,:3,3] = original+directions@offset
            pose = dict(subject, entity_to_world=roots.tolist())
            body = render_parts(scene_parts(dict(entities=[pose]),t),K,camera,height,width)[0]
            trials.append(fragment_cost(body<depth,mask,box))
        roots[t,:3,3] = original
        values = np.asarray(trials)
        scores = values[:,0]+.12*(offsets**2).sum(1)
        scores[(values[:,1] < values[zero,1]-.005) | (values[:,2] < values[zero,2])] = np.inf
        contexts[t] = (directions,scores,values)
    if not contexts:
        return []
    hold = np.where(np.arange(len(offsets))==zero,0.,np.inf)
    first,last = min(contexts)-1,max(contexts)+1
    transition = .14*((offsets[:,None]-offsets[None])**2).sum(-1)
    scores,parents = hold,[]
    for t in range(first+1,last+1):
        previous = scores[:,None]+transition
        parents.append(previous.argmin(0))
        scores = previous.min(0)+(contexts[t][1] if t in contexts else hold)
    selected = [zero]
    for parent in reversed(parents):
        selected.append(int(parent[selected[-1]]))
    changes = []
    for t,index in zip(range(first,last+1),reversed(selected)):
        if index == zero:
            continue
        directions,_,values = contexts[t]
        roots[t,:3,3] += directions@offsets[index]
        changes.append(dict(subject=eid,frame=t,shift_px=(offsets[index]*radius).tolist(),
                            source_iou_before=float(values[zero,1]),source_iou_after=float(values[index,1]),
                            source_box_matched=bool(values[index,2])))
    if changes:
        subject['entity_to_world'] = roots.tolist()
    return changes
