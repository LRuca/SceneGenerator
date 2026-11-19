"""Provider-source generation is separate from proxy approval and retains time."""
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import generate_seedance_source as source
import import_source_video


class ProviderSourceTests(unittest.TestCase):
    def test_paid_attempt_is_idempotent_and_has_no_proxy_approval(self):
        class Client:
            def __init__(self):self.calls=[]
            def api(self,route,payload):
                self.calls.append((route,payload));return dict(task_id=17,status='pending')
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);recipe=root/'recipe.json'
            recipe.write_text(json.dumps(dict(source_prompt='People cross a large hall.',seed=78)))
            client=Client();out=root/'provider'
            first=source.submit(recipe,out,client);self.assertEqual(source.submit(recipe,out,client),first)
            self.assertEqual(len(client.calls),1)
            self.assertEqual(client.calls[0][1]['generation_type'],'text2video')
            self.assertNotIn('reference_videos',client.calls[0][1]['params'])
            self.assertFalse((out/'acceptance.json').exists())
            recipe.write_text(json.dumps(dict(source_prompt='Another event.',seed=78)))
            with self.assertRaises(ValueError):source.submit(recipe,out,client)

    def test_uncertain_paid_attempt_is_not_resubmitted(self):
        class Client:
            def __init__(self):self.calls=0
            def api(self,*args):self.calls+=1;raise TimeoutError('uncertain submit')
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);recipe=root/'recipe.json'
            recipe.write_text(json.dumps(dict(source_prompt='An event.',seed=78)))
            client=Client();out=root/'provider'
            with self.assertRaises(TimeoutError):source.submit(recipe,out,client)
            with self.assertRaises(RuntimeError):source.submit(recipe,out,client)
            self.assertEqual(client.calls,1)

    def test_import_preserves_all_native_frames_and_fps(self):
        import numpy as np
        import imageio.v2 as iio
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);video=root/'provider.mp4'
            frames=np.zeros((12,48,64,3),dtype='uint8')
            for i in range(12):frames[i,:,i:i+4,0]=255
            iio.mimwrite(video,frames,fps=24,codec='libx264',macro_block_size=1)
            artifact=root/'artifact.json';artifact.write_text(json.dumps(dict(task_id=17,sha256=hashlib.sha256(video.read_bytes()).hexdigest())))
            recipe=root/'recipe.json';recipe.write_text(json.dumps(dict(id='fixture',source_model='seedance-2.5',seed=78,source_prompt='Moving fixture.',source_family='test')))
            out=root/'imported'
            args=['import_source_video','--video',str(video),'--recipe',str(recipe),'--out',str(out),'--provider-artifact',str(artifact)]
            with patch.object(sys,'argv',args):import_source_video.main()
            meta=json.loads((out/'run.json').read_text())
            self.assertEqual(meta['frames'],12);self.assertAlmostEqual(meta['fps'],24)
            self.assertEqual(meta['size'],[64,48]);self.assertIsNone(meta['steps'])
            array=np.load(out/'rgb.npy');self.assertEqual(array.shape,(12,48,64,3))
            self.assertGreater(float(array[-1,:,11:15,0].mean()),.6)


if __name__=='__main__':unittest.main()
