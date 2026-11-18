"""Explicit primitive timelines for coarse humans and articulated key props.

This representation stores actual rigid part transforms, never per-vertex warps.
Joint state and evidence are retained separately from rendered primitive state.
"""
import numpy as np

SCHEMA = 'scene_baseline.articulated_proxy.v15'


def validate(state, n):
    if state.get('schema') != SCHEMA:
        raise ValueError('Articulated proxy schema')
    kinds = state['part_kinds']
    if not kinds or any(k not in {'box', 'sphere', 'cylinder', 'cone', 'plane'} for k in kinds):
        raise ValueError('Articulated primitive kinds')
    if len(state['part_ids']) != len(kinds) or len(set(state['part_ids'])) != len(kinds):
        raise ValueError('Articulated component identity')
    transforms = np.asarray(state['part_to_entity'], float)
    if transforms.shape != (n, len(kinds), 4, 4) or not np.isfinite(transforms).all():
        raise ValueError('Articulated part timeline')
    if not np.allclose(transforms[..., 3, :], [0, 0, 0, 1]):
        raise ValueError('Articulated homogeneous transforms')
    linear = transforms[..., :3, :3]
    if np.any(np.linalg.det(linear) <= 0):
        raise ValueError('Positive articulated part scale required')
    # Rotated boxes/spheres are allowed; shear is not.
    gram = linear.swapaxes(-1, -2) @ linear
    diag = np.zeros_like(gram)
    diag[..., range(3), range(3)] = gram[..., range(3), range(3)]
    if not np.allclose(gram, diag, rtol=1e-5, atol=1e-7):
        raise ValueError('Articulated parts must not shear')
    if len(state.get('state_source', [])) != n:
        raise ValueError('Articulated evidence timeline')


def parts(entity, t):
    state = entity['deformation']
    root = np.asarray(entity['entity_to_world'])[t]
    return [dict(kind=kind, entity_id=entity['id'], component=name,
                 canonical_to_world=(root @ np.asarray(local)).tolist(),
                 state_source=state['state_source'][t])
            for kind, name, local in zip(state['part_kinds'], state['part_ids'],
                                         state['part_to_entity'][t])]


def human_transforms(height, angles):
    """Foot support, shin/thigh/torso boxes and attached spherical head.

    Local Y is up, local X is the sagittal direction. Positive angles bend
    toward -X. Exactly two relative bending DOFs: knee and waist.
    Global root rotation/translation remain separate scene parameters.
    """
    import torch
    n = len(angles)
    f = lambda value: torch.as_tensor(value, dtype=angles.dtype, device=angles.device)
    eye = torch.eye(3, dtype=angles.dtype, device=angles.device).expand(n, 3, 3)

    def rotation(theta):
        c, s = torch.cos(theta), torch.sin(theta)
        zero, one = torch.zeros_like(c), torch.ones_like(c)
        return torch.stack([c, -s, zero, s, c, zero, zero, zero, one], -1).reshape(n, 3, 3)

    def matrix(center, size, R):
        top = torch.cat([R * (height * f(size))[None, None, :], center[..., None]], -1)
        bottom = f([0, 0, 0, 1]).expand(n, 1, 4)
        return torch.cat([top, bottom], -2)

    r1 = rotation(angles[:, 0])
    r2 = rotation(angles[:, 0] + angles[:, 1])
    ankle = f([0, .02, 0]).expand(n, 3) * height
    knee = ankle + f([0, .26, 0]) * height
    waist = knee + r1[..., :, 1] * (.25 * height)
    neck = waist + r2[..., :, 1] * (.31 * height)
    head = neck + r2[..., :, 1] * (.08 * height)
    matrices = torch.stack([
        matrix(f([0, .01, 0]).expand(n, 3) * height, [.20, .02, .18], eye),
        matrix((ankle + knee) / 2, [.09, .26, .14], eye),
        matrix((knee + waist) / 2, [.11, .25, .18], r1),
        matrix((waist + neck) / 2, [.14, .31, .24], r2),
        matrix(head, [.16, .16, .16], eye),
    ], 1)
    landmarks = torch.stack([head, waist, knee, ankle], 1)
    return matrices, landmarks


HUMAN_KINDS = ['box', 'box', 'box', 'box', 'sphere']
HUMAN_IDS = ['foot_support', 'shin', 'thigh', 'torso', 'head']
