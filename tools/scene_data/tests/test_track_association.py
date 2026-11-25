import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from track_association import resolve_duplicate_tracks, stitch_fragments


class DuplicateTrackTests(unittest.TestCase):
    def test_resolved_interval_can_confirm_an_identity_for_a_later_duplicate(self):
        early = np.zeros((14, 40, 40), bool)
        late = np.zeros_like(early)
        early[:5, 10:20, 10:20] = True
        early[9:, 10:20, 20:30] = True
        late[:] = early
        late[6:9, 10:20, 20:30] = True
        cleaned, report = resolve_duplicate_tracks(dict(early=early, late=late),
                                                   dict(early={2}, late={7, 11}))
        self.assertEqual([row['winner'] for row in report], ['early','late'])
        np.testing.assert_array_equal(cleaned['early'][5:], False)
        np.testing.assert_array_equal(cleaned['late'][:5], False)

    def test_separates_duplicate_runs_without_inventing_observations(self):
        early = np.zeros((12, 40, 40), bool)
        late = np.zeros_like(early)
        early[:4, 10:20, 10:20] = True
        early[6:, 10:20, 20:30] = True
        late[6:, 10:20, 20:30] = True
        original = early.copy()
        masks = dict(early=early, late=late)
        cleaned, report = resolve_duplicate_tracks(masks, dict(early={2}, late={8}))
        self.assertEqual(report[0]['removed_frames'], list(range(6, 12)))
        np.testing.assert_array_equal(early, original)
        np.testing.assert_array_equal(cleaned['early'][:6], early[:6])
        self.assertFalse(cleaned['early'][6:].any())
        np.testing.assert_array_equal(cleaned['late'], late)

        ambiguous, report = resolve_duplicate_tracks(masks, dict(early={2, 9}, late={8}))
        self.assertEqual(report[0]['status'], 'unresolved')
        np.testing.assert_array_equal(ambiguous['early'], early)

def test_only_continuous_same_parent_identity_can_stitch():
 p=np.ones((20,40,40),bool);m=np.zeros((2,20,40,40),bool)
 m[0,:9,10:25,10:25]=True;m[1,10:,11:26,10:25]=True
 merged,q=stitch_fragments(m,p);assert q['passed'] and merged.sum()==m.sum() and not merged[9].any()
 simultaneous=m.copy();simultaneous[1,8]=simultaneous[1,10]
 assert not stitch_fragments(simultaneous,p)[1]['passed']
 jumped=np.zeros_like(m);jumped[0]=m[0];jumped[1,10:,27:39,27:39]=True
 assert not stitch_fragments(jumped,p)[1]['passed']
 assert not stitch_fragments(m,np.zeros_like(p))[1]['passed']

if __name__=='__main__':
 test_only_continuous_same_parent_identity_can_stitch();print('PASS identity stitching, co-visible ambiguity, jumps and parent membership')
