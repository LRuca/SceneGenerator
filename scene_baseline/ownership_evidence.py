"""Depth-order evidence within represented geometry; missing coverage stays separate."""
import numpy as np

def ownership_evidence(source_visible,owner_amodal,wrong_front):
 source_visible=np.asarray(source_visible,bool);owner_amodal=np.asarray(owner_amodal,bool);wrong_front=np.asarray(wrong_front,bool)
 supported=source_visible&owner_amodal;stolen=supported&wrong_front
 return {'fraction':float(stolen.sum()/max(supported.sum(),1)),'pixels':int(stolen.sum()),'represented_source_pixels':int(supported.sum()),'unrepresented_source_pixels':int((source_visible&~owner_amodal).sum()),'full_mask_fraction':float((source_visible&wrong_front).sum()/max(source_visible.sum(),1)),'known':bool(supported.sum()>=20)}
