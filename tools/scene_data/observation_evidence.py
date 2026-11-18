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
