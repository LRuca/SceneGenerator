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
