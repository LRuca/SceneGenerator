"""Parser-only reuse must not mix geometry from a different video or timeline."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import contextlib
import io

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reuse_geometry import link_geometry, reference


class GeometryReuseTests(unittest.TestCase):
    def test_missing_source_is_rejected_before_execution(self):
        import run_pipeline
        import runner
        for module, extra in ((run_pipeline, []), (runner, ['--stage', 'source'])):
            with self.subTest(module=module.__name__), \
                 patch.object(sys, 'argv', ['test', '--recipe', 'missing', '--out', 'missing', '--reuse-geometry', *extra]), \
                 patch('subprocess.run', side_effect=AssertionError('Must not generate')), \
                 contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    module.main()
                self.assertEqual(error.exception.code, 2)

    def setup_runs(self, workspace):
        source, output = workspace / 'source', workspace / 'new'
        source.mkdir(); output.mkdir()
        destination = output / 'case_n50'; destination.mkdir()
        (source / 'rgb.npy').write_bytes(b'immutable source rgb')
        (source / 'run.json').write_text(json.dumps({'rgb_sha256': reference(source / 'rgb.npy')['sha256'], 'frames': 49, 'fps': 16}))
        for name in ('rgb.npy', 'run.json'):
            (destination / name).symlink_to(source / name)
        geometry = source / 'geometry'; geometry.mkdir()
        (geometry / 'geometry.npz').write_bytes(b'geometry prediction')
        doc = {'source_rgb': reference(source / 'rgb.npy'), 'script': reference(source / 'run.json'),
               'geometry': reference(geometry / 'geometry.npz'), 'frames': 49, 'fps': 16}
        (geometry / 'manifest.json').write_text(json.dumps(doc))
        return source, destination, output, geometry, doc

    def test_only_verified_geometry_is_linked_and_reuse_is_immutable(self):
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp); source, destination, output, geometry, _ = self.setup_runs(workspace)
            before = (geometry / 'manifest.json').read_bytes()
            link_geometry(source, destination, output, workspace)
            self.assertEqual((destination / 'geometry').resolve(), geometry.resolve())
            self.assertEqual((geometry / 'manifest.json').read_bytes(), before)
            self.assertFalse((destination / 'sam').exists())
            self.assertEqual(json.loads((output / 'geometry_reuse.json').read_text())['manifest'], reference(geometry / 'manifest.json'))
            with self.assertRaises(FileExistsError):
                link_geometry(source, destination, output, workspace)

    def test_other_video_with_same_timeline_is_rejected_before_linking(self):
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp); source, destination, output, geometry, doc = self.setup_runs(workspace)
            other = workspace / 'other.npy'; other.write_bytes(b'other source')
            doc['source_rgb'] = reference(other)
            (geometry / 'manifest.json').write_text(json.dumps(doc))
            with self.assertRaisesRegex(ValueError, 'does not belong'):
                link_geometry(source, destination, output, workspace)
            self.assertFalse((destination / 'geometry').exists())

    def test_tampered_prediction_or_source_timeline_cannot_be_reused(self):
        for failure in ('data', 'timeline'):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as tmp:
                workspace = Path(tmp); source, destination, output, geometry, doc = self.setup_runs(workspace)
                if failure == 'data':
                    (geometry / 'geometry.npz').write_bytes(b'changed')
                else:
                    doc['frames'] = 48; (geometry / 'manifest.json').write_text(json.dumps(doc))
                with self.assertRaises(ValueError):
                    link_geometry(source, destination, output, workspace)
                self.assertFalse((output / 'geometry_reuse.json').exists())

    def test_native_subsample_can_be_reused_but_wrong_times_cannot(self):
        import numpy as np
        for wrong_times in (False, True):
            with self.subTest(wrong_times=wrong_times), tempfile.TemporaryDirectory() as tmp:
                workspace = Path(tmp)
                source, destination, output, geometry, doc = self.setup_runs(workspace)
                meta = {'rgb_sha256': reference(source / 'rgb.npy')['sha256'], 'frames': 97, 'fps': 24}
                (source / 'run.json').write_text(json.dumps(meta))
                indices = np.arange(0, 97, 2)
                np.savez(geometry / 'geometry.npz', frame_indices=indices, depth=np.zeros((49, 2, 2)),
                         times_s=indices / 24 + (.1 if wrong_times else 0))
                doc.update(script=reference(source / 'run.json'), geometry=reference(geometry / 'geometry.npz'),
                           fps=24, source_frame_indices=indices.tolist())
                (geometry / 'manifest.json').write_text(json.dumps(doc))
                if wrong_times:
                    with self.assertRaisesRegex(ValueError, 'times differ'):
                        link_geometry(source, destination, output, workspace)
                    self.assertFalse((destination / 'geometry').exists())
                else:
                    link_geometry(source, destination, output, workspace)
                    self.assertTrue((destination / 'geometry').is_symlink())


if __name__ == '__main__':
    unittest.main()
