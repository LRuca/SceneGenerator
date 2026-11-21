"""Depth-order evidence within represented geometry; missing coverage stays separate."""
import numpy as np

def source_owners(masks, ids, relations=()):
    """Keep only unambiguous source ownership, including structural regions."""
    from .structure_refinement import polygon_mask

    visible = {eid: mask.copy() for eid, mask in zip(ids, masks)}
    n, h, w = masks.shape[1:]
    for relation in relations:
        if not relation.get('source_regions'):
            continue
        eid = relation['subject']
        if eid not in visible:
            visible[eid] = np.zeros((n, h, w), dtype=bool)
        for region in relation['source_regions']:
            visible[eid][region['frame']] |= polygon_mask(region['polygon'], h, w)
    exclusive = np.sum(list(visible.values()), axis=0) == 1
    return {eid: mask & exclusive for eid, mask in visible.items()}


def ownership_evidence(source_visible,owner_amodal,wrong_front):
 source_visible=np.asarray(source_visible,bool);owner_amodal=np.asarray(owner_amodal,bool);wrong_front=np.asarray(wrong_front,bool)
 supported=source_visible&owner_amodal;stolen=supported&wrong_front
 return {'fraction':float(stolen.sum()/max(supported.sum(),1)),'pixels':int(stolen.sum()),'represented_source_pixels':int(supported.sum()),'unrepresented_source_pixels':int((source_visible&~owner_amodal).sum()),'full_mask_fraction':float((source_visible&wrong_front).sum()/max(source_visible.sum(),1)),'known':bool(supported.sum()>=20)}
