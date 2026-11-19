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


def _sinusoid_minimum(a,b,c,lower,upper):
    """Exact extrema of each vertex's projected revolute trajectory on an interval."""
    values=[a*np.cos(lower)+b*np.sin(lower)+c,a*np.cos(upper)+b*np.sin(upper)+c]
    phase=np.arctan2(b,a)+np.pi
    first=np.ceil((lower-phase)/(2*np.pi)).astype(int)
    last=np.floor((upper-phase)/(2*np.pi)).astype(int)
    for k in range(int(first.min()),int(last.max())+1):
        angle=phase+2*np.pi*k
        value=np.where((angle>=lower)&(angle<=upper),a*np.cos(angle)+b*np.sin(angle)+c,np.inf)
        values.append(value)
    return np.min(values,axis=0)


def _fixed_support_envelope(entity,up,pose):
    """Prove moving boxes stay above stationary support for the full joint range."""
    from .representation_v21 import PrimitiveState
    state=PrimitiveState(entity,len(entity['deformation']['part_to_entity']),optimize=False)
    if state.mode!='revolute_assembly':raise SupportConstraintError('Fixed support envelope requires one observed revolute joint')
    if any(p['kind'] not in ('box','plane') for p in entity['parts']):
        raise SupportConstraintError('Fixed support envelope currently requires analytic box/slab parts')
    matrices=state.rest.detach().numpy().astype(float);moving=state.moving
    fixed=[j for j in range(len(matrices)) if j not in moving]
    if not fixed:raise SupportConstraintError('Moving assembly has no stationary supporting part')
    corners=np.array(np.meshgrid(*[[-.5,.5]]*3)).reshape(3,-1).T
    vertices=np.einsum('pkj,vj->pvk',matrices[:,:3,:3],corners)+matrices[:,None,:3,3]
    normal=pose[:3,:3].T@up
    floor=float(np.min(vertices[fixed]@normal));records=[]
    initial=float(state.initial_angles[0,0]);bounds=state.bounds.detach().numpy()[0].astype(float)
    lower,upper=bounds-initial
    for k,index in enumerate(moving):
        axis=state.axes[k].detach().numpy().astype(float);axis/=np.linalg.norm(axis)
        pivot=state.pivots[k].detach().numpy().astype(float);u=vertices[index]-pivot
        parallel=(u@axis)[:,None]*axis;perpendicular=u-parallel
        a=perpendicular@normal;b=np.cross(axis,u)@normal;c=(pivot+parallel)@normal
        minimum=float(np.min(_sinusoid_minimum(a,b,c,lower,upper)))
        if minimum<floor-1e-6:
            raise SupportConstraintError('Moving part can undercut the stationary support envelope within allowed joint bounds')
        records.append(dict(part=entity['parts'][index]['id'],minimum_height=minimum))
    return floor,dict(policy='fixed stationary support envelope proven over full allowed joint interval',
        fixed_parts=[entity['parts'][j]['id'] for j in fixed],fixed_bottom_height=floor,
        joint_bounds_rad=bounds.tolist(),moving_parts=records)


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
        moving_joint=not locks.get('lock_joint',False)
        envelope=None
        if not all(locks.get(k) for k in ('lock_shape', 'lock_yaw')):
            raise SupportConstraintError('Shared contact calibration must freeze shape, joints and orientation')
        if moving_joint:
            if locks.get('contact_joint_policy')!='fixed_support_envelope':
                raise SupportConstraintError('Shared contact calibration must freeze joints or prove a fixed support envelope')
            fixed_bottom,envelope=_fixed_support_envelope(child,up,cp)
            bottom=np.array([fixed_bottom])
        else:bottom, _ = _height_extrema(child, up, cp)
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
        if envelope is not None:constraints[child_id]['joint_support_envelope']=envelope
    return constraints


def project_translation(center, normal, root_height):
    """Works on numpy arrays and torch tensors, preserving tangent gradients."""
    return center + (root_height - (center * normal).sum(-1))[..., None] * normal
