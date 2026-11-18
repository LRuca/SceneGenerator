"""Select shared rigid extent using the most observable surface projections."""
import numpy as np

def shared_lid_extent(lengths,visibility,min_frames=3):
 lengths=np.asarray(lengths,float);visibility=np.asarray(visibility,float)
 if len(lengths)<min_frames or lengths.shape!=visibility.shape or not np.isfinite(lengths).all() or (lengths<=0).any():raise ValueError('Invalid lid extent evidence')
 stable=np.array([np.median(visibility[max(0,t-1):min(len(visibility),t+2)]) for t in range(len(visibility))])
 threshold=.7*float(stable.max());selected=np.flatnonzero(stable>=threshold)
 if len(selected)<min_frames:raise ValueError('Insufficient high-visibility lid extent frames')
 value=float(np.median(lengths[selected]))
 return value,{'selected_evidence_indices':selected.tolist(),'relative_extent_dispersion':float(np.std(lengths[selected])/value),'visibility_threshold':float(threshold),'method':'shared rigid extent from most front-facing projected surface observations; median within stable high-visibility band','limitations':['Single-view predicted depth remains approximate','Large projection does not prove unoccluded complete surface']}
