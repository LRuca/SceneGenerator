"""Evidence-bound contact for a stationary assembly on a horizontal support.

This reduces translation to the support tangent plane. It does not infer missing
support, move the table, alter object shape, or certify predicted depth as truth.
"""
import numpy as np


class SupportConstraintError(ValueError):
    pass


def _stationary_pose(entity):
    poses = np.asarray(entity['entity_to_world'], dtype=float)
    if not np.allclose(poses, poses[0], atol=1e-7, rtol=0):
        raise SupportConstraintError('Contact projection needs a stationary root')
    return poses[0]


def _height_extrema(entity, up, pose):
    matrices = np.asarray(entity.get('deformation', {}).get(
        'part_to_entity', [[p['canonical_to_entity'] for p in entity['parts']]]), dtype=float)
    if any(p['kind'] not in ('box', 'plane') for p in entity['parts']):
        raise SupportConstraintError('Exact contact currently requires box/slab parts')
    corners = np.array(np.meshgrid(*[[-.5, .5]] * 3)).reshape(3, -1).T
    local = np.einsum('tpkj,vj->tpvk', matrices[:, :, :3, :3], corners) + matrices[:, :, None, :3, 3]
    heights = np.einsum('tpvj,j->tpv', local, pose[:3, :3].T @ up)
    return heights.min((1, 2)), heights.max((1, 2))


def contact_constraints(scene, selected, optimized=None, allow_rigid_tangent_motion=False):
    """Return shared root-height targets, only for explicit supported_by relations."""
    optimized=set(selected) if optimized is None else set(optimized)
    up = np.asarray(scene['ground_normal'], dtype=float)
    if not np.isfinite(up).all() or not np.isclose(np.linalg.norm(up), 1, atol=1e-5):
        raise SupportConstraintError('Invalid support normal')
    entities = {e['id']: e for e in scene['entities']}
    constraints = {}
    for child_id in selected:
        child = entities[child_id]
        relations = [r for r in scene.get('relations', [])
                     if r.get('relation') == 'supported_by' and r['subject'] == child_id]
        if len(relations) != 1:
            raise SupportConstraintError('Need one explicit support for each calibrated assembly')
        parent = entities[relations[0]['object']]
        if parent['id'] in optimized:
            locks=parent.get('fit_constraints',{})
            if locks.get('root_translation_mode')!='support_normal' or not all(locks.get(k) for k in ('lock_shape','lock_yaw')):
                raise SupportConstraintError('A selected support may only translate along its frozen normal')
        if parent.get('initialization', {}).get('representation') != 'horizontal_surface':
            raise SupportConstraintError('Contact requires an observed horizontal support surface')
        tangent_motion=allow_rigid_tangent_motion and child.get('motion') in ('static','rigid') and not child.get('deformation')
        if tangent_motion:
            poses=np.asarray(child['entity_to_world'],dtype=float)
            if not np.allclose(poses[:,:3,:3],poses[0,:3,:3],atol=1e-7,rtol=0):
                raise SupportConstraintError('Tangent contact requires fixed rigid orientation')
            cp=poses[0]
        else:cp=_stationary_pose(child)
        pp=_stationary_pose(parent)
        if not np.isclose(abs(pp[:3, 1] @ up), 1, atol=1e-5):
            raise SupportConstraintError('Support frame disagrees with its plane normal')
        locks = child['fit_constraints']
        if not all(locks.get(k) for k in ('lock_shape', 'lock_joint', 'lock_yaw')):
            raise SupportConstraintError('Shared contact calibration must freeze shape, joints and orientation')
        bottom, _ = _height_extrema(child, up, cp)
        _, top = _height_extrema(parent, up, pp)
        if np.ptp(bottom) > 1e-6 or np.ptp(top) > 1e-6:
            raise SupportConstraintError('A single root translation cannot preserve this changing contact')
        plane_height = float(pp[:3, 3] @ up + top[0])
        target = plane_height - float(bottom[0])
        constraints[child_id] = {'parent': parent['id'], 'normal': up.tolist(),
            'root_height': target, 'support_plane_height': plane_height,
            'local_bottom_height': float(bottom[0]),
            'initial_contact_gap': float(cp[:3, 3] @ up - target),
            'policy': 'exact support contact; rigid tangent trajectory' if tangent_motion else 'exact support contact; shared translation in the tangent plane'}
    return constraints


def project_translation(center, normal, root_height):
    """Works on numpy arrays and torch tensors, preserving tangent gradients."""
    return center + (root_height - (center * normal).sum(-1))[..., None] * normal
