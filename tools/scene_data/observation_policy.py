"""Select a component query time from parent visibility, without case coordinates."""
import numpy as np

def parent_visibility_frame(mask):
 mask=np.asarray(mask,bool)
 if mask.ndim!=3 or len(mask)<3:raise ValueError('Expected temporal parent masks')
 area=mask.sum((1,2)).astype(float)
 # Avoid single-frame segmentation spikes. Exclude frame-edge truncation when
 # any fully contained parent observations are available.
 score=np.array([np.median(area[max(0,t-2):min(len(area),t+3)]) for t in range(len(area))])
 border=mask[:,0,:].any(1)|mask[:,-1,:].any(1)|mask[:,:,0].any(1)|mask[:,:,-1].any(1)
 valid=(area>=20)&~border
 if valid.any():score[~valid]=-np.inf
 elif not (area>=20).any():raise ValueError('Parent not observed')
 frame=int(np.argmax(score))
 return frame,{'policy':'parent_max_visible_area','temporal_window':5,'selected_frame':frame,'parent_visible_pixels':int(area[frame]),'parent_cropped':bool(border[frame]),'limitation':'Parent expansion is an observability heuristic, not proof of unique part identity'}
