"""Candidate contact points on the finite underside of a proxy part."""
import numpy as np


def sampled_patch(anchor, half_extent):
    """Sample a centered lower face patch in the proxy's X/Z tangent axes."""
    center = np.asarray(anchor, dtype=float)
    x = np.linspace(-half_extent[0], half_extent[0], 7)
    z = np.linspace(-half_extent[1], half_extent[1], 9)
    dx, dz = np.meshgrid(x, z, indexing='ij')
    offsets = np.column_stack([dx.ravel(), np.zeros(dx.size), dz.ravel()])
    return center + offsets


def contact_cost(gap, overflow, image_error):
    """Order samples by physical and image agreement, in audit units."""
    gap, overflow = abs(gap) / .08, overflow / .03
    failure = (gap > 1.) | (overflow > 1.) | (image_error > 1.)
    return gap**2 + overflow**2 + image_error**2 + 100. * failure
