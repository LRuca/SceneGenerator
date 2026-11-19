"""Complete an inferred box extent behind its observed camera-facing envelope.

A visible point-cloud bound is not the complete solid's center. When a shared
shape prior expands one axis, preserve the near bound instead of moving that
surface toward the camera. This is an explicit single-sided envelope prior,
not a measurement of an invisible back face.
"""
import numpy as np


class ExtentUnresolved(ValueError):
    pass


def anchored_extent(lower, upper, inferred_size, camera_positions, axes):
    """Inputs and returned center share an orthonormal object-axis coordinate frame."""
    lower=np.asarray(lower,float);upper=np.asarray(upper,float);size=np.asarray(inferred_size,float)
    cameras=np.asarray(camera_positions,float);axes=list(axes)
    if lower.shape!=(3,) or upper.shape!=(3,) or size.shape!=(3,) or cameras.ndim!=2 or cameras.shape[1]!=3:
        raise ValueError('Amodal extent coordinates differ')
    if not all(np.isfinite(x).all() for x in (lower,upper,size,cameras)) or not len(cameras):
        raise ValueError('Invalid amodal extent evidence')
    observed=upper-lower
    if (observed<=0).any() or (size<=0).any() or len(axes)!=len(set(axes)) or any(i not in range(3) for i in axes):
        raise ValueError('Invalid box extents or expanded axes')
    if any(not np.isclose(size[i],observed[i]) for i in range(3) if i not in axes):
        raise ValueError('An undeclared extent changed')
    center=(lower+upper)/2;original=center.copy();decisions=[]
    for axis in axes:
        if size[axis]<observed[axis] and not np.isclose(size[axis],observed[axis]):
            raise ExtentUnresolved('Inferred box extent would remove observed surface support')
        if np.allclose(size[axis],observed[axis]):
            decisions.append(dict(axis=axis,side='unchanged',shift=0.));continue
        if (cameras[:,axis]<lower[axis]).all():
            center[axis]=lower[axis]+size[axis]/2
            side='lower'
        elif (cameras[:,axis]>upper[axis]).all():
            center[axis]=upper[axis]-size[axis]/2
            side='upper'
        else:
            raise ExtentUnresolved('Camera evidence does not identify a shared single-sided envelope')
        decisions.append(dict(axis=axis,side=side,observed_bound=float(lower[axis] if side=='lower' else upper[axis]),
                              shift=float(center[axis]-original[axis])))
    return center,dict(method='single-sided camera-facing observed envelope preserved under inferred extent expansion',
        observed_lower=lower.tolist(),observed_upper=upper.tolist(),observed_size=observed.tolist(),inferred_size=size.tolist(),
        observed_envelope_center=original.tolist(),amodal_center=center.tolist(),decisions=decisions,
        prior_status='Unseen extent and inferred center remain hypotheses; source/full-scene/action/contact/visual gates still required.')
