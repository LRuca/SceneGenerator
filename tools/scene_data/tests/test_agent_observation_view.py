"""Explicit identities preserve raw pixels and source binding."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from agent_observation_view import build,ref


class AgentObservationViewTests(unittest.TestCase):
    def fixture(self,root):
        source=root/'source';(source/'geometry').mkdir(parents=True)
        (source/'rgb.mp4').write_bytes(b'current-source')
        (source/'geometry/manifest.json').write_text('{}')
        raw=root/'raw/chair';raw.mkdir(parents=True)
        masks=np.zeros((2,3,8,8),bool);masks[0,:,:,1:3]=True;masks[1,:,:,5:7]=True
        np.savez_compressed(raw/'masks.npz',masks=masks,ids=np.array(['chair:0','chair:1']))
        report=dict(query='chair',geometry_manifest=ref(source/'geometry/manifest.json'),
                    data=ref(raw/'masks.npz'),candidate_ids=['chair:0','chair:1'])
        (raw/'manifest.json').write_text(json.dumps(report))
        decision=dict(source_video_sha256=ref(source/'rgb.mp4')['sha256'],
            geometry=ref(source/'geometry/manifest.json'),reviewer='test-agent',analysis='two distinct chairs',
            selections=[dict(entity='right_chair',observation='chair',candidate_id='chair:1',
                raw_manifest=ref(raw/'manifest.json'),evidence_frames=[0,2],evidence='rightmost chair remains the same')])
        path=root/'choice.json';path.write_text(json.dumps(decision))
        return source,raw.parent,path,masks

    def test_nonfirst_candidate_is_copied_exactly_and_raw_is_unchanged(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);source,raw,path,masks=self.fixture(root)
            before=ref(raw/'chair/masks.npz');build(source,[raw],path,root/'view')
            with np.load(root/'view/right_chair/masks.npz') as selected:
                np.testing.assert_array_equal(selected['masks'][0],masks[1])
            self.assertEqual(before,ref(raw/'chair/masks.npz'))
            self.assertEqual((root/'view/chair').resolve(),(raw/'chair').resolve())

    def test_changed_source_stops_before_view_creation(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);source,raw,path,_=self.fixture(root)
            (source/'rgb.mp4').write_bytes(b'other-source')
            with self.assertRaises(ValueError):build(source,[raw],path,root/'view')
            self.assertFalse((root/'view').exists())

    def test_absent_candidate_stops_before_view_creation(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);source,raw,path,_=self.fixture(root)
            decision=json.loads(path.read_text());decision['selections'][0]['candidate_id']='absent'
            path.write_text(json.dumps(decision))
            with self.assertRaises(ValueError):build(source,[raw],path,root/'view')
            self.assertFalse((root/'view').exists())


if __name__=='__main__':unittest.main()
