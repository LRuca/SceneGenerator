"""Expected evidence failures, distinct from configuration/runtime failures."""
import json
from pathlib import Path


class ObservationEvidenceError(ValueError):
    def __init__(self, issue, parent, candidate_ids):
        self.evidence = {'issue': issue, 'parent': str(parent),
                         'candidate_ids': candidate_ids}
        super().__init__(f'{issue}: {len(candidate_ids)} parent candidates')


def unique_parent_manifest(path):
    """Do not guess identities; missing/malformed manifests remain real errors."""
    path = Path(path)
    meta = json.loads(path.read_text())
    ids = meta['candidate_ids']
    if not isinstance(ids, list):
        raise TypeError('candidate_ids must be a list')
    if meta.get('status')=='blocked_observation_evidence':
        raise ObservationEvidenceError('blocked_parent_evidence',path,ids)
    if len(ids) != 1:
        raise ObservationEvidenceError('unresolved_parent_identity', path, ids)
    return meta


def canonical_fallbacks(recipe):
    """Semantic topology supplies a bounded vocabulary, never metric hints."""
    result = {}
    for entity in recipe['scene_plan']['entities']:
        if entity['representation'] == 'hollow_revolute':
            result[entity['observation']] = ['box']
            result[entity['lid_observation']] = ['lid']
    return result


def query_sequence(primary, fallbacks):
    return list(dict.fromkeys([primary, *fallbacks]))


def may_try_fallback(candidate_ids):
    # Existing ambiguous, sparse or co-visible detections cannot be erased by
    # asking a broader noun. Fragment association remains a separate policy.
    return len(candidate_ids) == 0


def query_attempt_schedule(primary, fallbacks, frame, frame_count):
    """Bounded semantic/time anchors after complete absence, not pixel search."""
    attempts = [(q, frame) for q in query_sequence(primary, fallbacks)]
    if fallbacks:
        attempts += [(fallbacks[0], t) for t in (frame_count // 2, frame_count - 1)]
    return list(dict.fromkeys(attempts))


def needs_more_query_evidence(candidate_ids,visible_frames,min_frames=10):
    # Multiple candidates always stop. A unique short track can request more
    # evidence, but is retained and must agree with any later selected track.
    return not candidate_ids or (len(candidate_ids)==1 and visible_frames[0]<min_frames)


def attempt_identity_agreement(previous,current,min_overlap=2,min_iou=.5):
    import numpy as np
    previous=np.asarray(previous,bool);current=np.asarray(current,bool)
    if previous.shape!=current.shape:raise ValueError('Cross-video query masks')
    overlap=previous.any((1,2))&current.any((1,2));frames=np.flatnonzero(overlap)
    ious=[float((previous[t]&current[t]).sum()/max((previous[t]|current[t]).sum(),1)) for t in frames]
    return {'passed':len(frames)>=min_overlap and min(ious,default=0)>=min_iou,
            'shared_frames':frames.tolist(),'per_frame_iou':ious,
            'policy':'all nonempty unique attempts need overlapping identity agreement; never best-score picking'}


def seed_membership(masks, points, labels):
    """A fresh point track must contain every positive and exclude every negative."""
    import numpy as np

    h, w = masks.shape[1:]
    index = np.floor(np.asarray(points) * [w, h]).astype(int)
    x, y = np.clip(index, [0, 0], [w - 1, h - 1]).T
    return np.all(masks[:, y, x] == np.asarray(labels, dtype=bool), axis=1)
