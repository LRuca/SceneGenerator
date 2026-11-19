"""Source-positive pairwise visibility for observed analytic components.

Candidate geometry never defines which source pixels are foreground. Evidence
regions are fixed by source positives and the background component's solo rays.
Only declared occludes relations and explicitly observed parts are applicable.
"""
import numpy as np
from PIL import Image
from .geometry import rays, ray_interval

WIDTH = 160  # Same raster and evidence limits as independent ownership review.
MIN_PIXELS = 20
MAX_FRACTION = .12


class VisibilityUnresolved(ValueError):
    def __init__(self, report):
        super().__init__('No shared hinge shape/state satisfies source-positive joint visibility')
        self.report = report


def dependency_order(entities, relations):
    """Compute anchors before their occluders; never reorder source mask ownership."""
    ids = [e['id'] for e in entities]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate entity identity')
    dependencies = {eid: set() for eid in ids}
    for relation in relations:
        if relation.get('relation') != 'occludes':
            continue
        front, back = relation['subject'], relation['object']
        if front not in dependencies or back not in dependencies or front == back:
            raise ValueError('Invalid visibility relation identity')
        # Only the joint hinge initializer needs this dependency. Reversible
        # occlusion between other entities must not create a false graph cycle.
        spec = entities[ids.index(front)]
        if spec['representation'] == 'hollow_revolute':
            dependencies[front].add(back)
    ordered = []
    while len(ordered) < len(ids):
        ready = [eid for eid in ids if eid not in ordered and dependencies[eid] <= set(ordered)]
        if not ready:
            raise ValueError('Cyclic joint visibility initialization dependencies')
        ordered.extend(ready)
    return [ids.index(eid) for eid in ordered]


def component_matrices(entity, component, n):
    """Use the actual initialized transform; do not estimate hidden components."""
    root = np.asarray(entity['entity_to_world'], float)
    if len(root) == 1:
        root = np.repeat(root, n, axis=0)
    if root.shape != (n, 4, 4):
        raise ValueError('Background root timeline differs')
    if entity['motion'] == 'deformable':
        from .articulated_proxy_v15 import SCHEMA
        state = entity['deformation']
        if state['schema'] != SCHEMA or component not in state['part_ids']:
            raise ValueError('Observed component requires an analytic part timeline')
        j = state['part_ids'].index(component)
        local = np.asarray(state['part_to_entity'], float)[:, j]
        kind = state['part_kinds'][j]
    else:
        part = next(p for p in entity['parts'] if p['id'] == component)
        local = np.repeat(np.asarray(part['canonical_to_entity'])[None], n, axis=0)
        kind = part['kind']
    return kind, root @ local


def constraints_for(front, source_front, initialized, relations, mask_loader):
    n = len(source_front)
    constraints = []
    for relation in relations:
        if relation.get('relation') != 'occludes' or relation['subject'] != front:
            continue
        back = relation['object']
        if back not in initialized:
            raise ValueError('Background anchor not initialized before occluding assembly')
        entity = initialized[back]
        for component, binding in entity.get('component_observations', {}).items():
            kind, matrices = component_matrices(entity, component, n)
            source_back = mask_loader(binding)
            if source_back.shape != source_front.shape:
                raise ValueError('Joint component observation timeline differs')
            constraints.append(dict(component=back+'/'+component, kind=kind, matrices=matrices,
                                    source_front=source_front, source_back=source_back,
                                    frames=relation.get('frames', list(range(n))), binding=binding))
    return constraints


def hit(kind, matrix, origin, directions):
    if not len(directions):
        return np.empty(0)
    inverse = np.linalg.inv(matrix)
    return ray_interval(inverse[:3, :3] @ origin + inverse[:3, 3],
                        directions @ inverse[:3, :3].T, 'box' if kind == 'plane' else kind)[0]


def prepare_constraints(constraints, bundle, base_matrices):
    """Cache fixed background/base depths. Candidate evaluation uses sparse rays."""
    prepared = {}
    for constraint in constraints:
        n, H, W = constraint['source_front'].shape
        h = round(WIDTH*H/W)
        A = np.array([[WIDTH/W, 0, (WIDTH/W-1)/2], [0, h/H, (h/H-1)/2], [0, 0, 1.]])
        for t in constraint['frames']:
            if not isinstance(t, (int, np.integer)) or not 0 <= t < n:
                raise ValueError('Invalid visibility relation frame')
            origin, directions = rays(A @ bundle['K'][t], bundle['c2w'][t], h, WIDTH)
            back_depth = hit(constraint['kind'], constraint['matrices'][t], origin, directions)
            amodal = np.isfinite(back_depth) & (back_depth > 0)
            resize = lambda m: np.asarray(Image.fromarray(m).resize((WIDTH, h), Image.Resampling.NEAREST), bool).ravel()
            front = resize(constraint['source_front'][t]); back = resize(constraint['source_back'][t])
            regions = [('background_visible', back & ~front & amodal),
                       ('foreground_excludes_background', front & ~back & amodal)]
            for direction, region in regions:
                count = int(region.sum())
                row = dict(frame=int(t), component=constraint['component'], direction=direction,
                           evidence_pixels=count, known=count >= MIN_PIXELS,
                           source_ambiguity_pixels=int((front & back).sum()),
                           source_positive_pixels=int((back & ~front).sum()) if direction == 'background_visible' else int((front & ~back).sum()),
                           origin=origin, rays=directions[region], back_depth=back_depth[region])
                base_depth = np.full(count, np.inf)
                for matrix in base_matrices[t]:
                    base_depth = np.minimum(base_depth, hit('box', matrix, origin, row['rays']))
                row['base_depth'] = base_depth
                prepared.setdefault(t, []).append(row)
    return prepared


def visibility_rows(matrix, prepared):
    rows = []
    for evidence in prepared:
        row = {k: v for k, v in evidence.items() if k not in ('origin', 'rays', 'back_depth', 'base_depth')}
        front_depth = np.minimum(evidence['base_depth'], hit('box', matrix, evidence['origin'], evidence['rays']))
        front_first = front_depth < evidence['back_depth']
        wrong = front_first if row['direction'] == 'background_visible' else ~front_first
        row.update(wrong_pixels=int(wrong.sum()), fraction=float(wrong.sum()/max(row['evidence_pixels'], 1)))
        row['passed'] = not row['known'] or row['fraction'] <= MAX_FRACTION
        rows.append(row)
    return rows


def contract(rows):
    return dict(passed=all(row['passed'] for row in rows),
                known_evidence_rows=sum(row['known'] for row in rows),
                unknown_evidence_rows=sum(not row['known'] for row in rows),
                rows=rows, width=WIDTH, minimum_evidence_pixels=MIN_PIXELS,
                max_fraction=MAX_FRACTION,
                scope='Pairwise assembly/base versus explicitly observed background components; no overlap is unknown. Does not certify full-scene visibility or unobserved anatomy.')
