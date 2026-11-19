"""A generator's effective negative condition must match its recorded metadata."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

WORKER = Path(__file__).resolve().parents[1] / 'workers/generate_sources.py'


class FakeComponent:
    pass


class FakePipe:
    sample_neg_prompt = 'static, still image, poor quality'

    def __init__(self):
        self.text_encoder = FakeComponent()
        self.vae = FakeComponent()
        self.calls = []

    def generate(self, prompt, **kwargs):
        self.calls.append((prompt, kwargs))
        return torch.zeros((3, 49, 16, 16))


class ConditioningTests(unittest.TestCase):
    def test_resolved_default_is_passed_and_bound_without_changing_it(self):
        spec = importlib.util.spec_from_file_location('source_worker_under_test', WORKER)
        worker = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(worker)
        config = SimpleNamespace(__name__='fake config', text_len=512,
                                 num_train_timesteps=1000, param_dtype=torch.bfloat16)
        pipe = FakePipe()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'cases.json').write_text(json.dumps({'cases': [
                {'id': 'case', 'film': 'test', 'source_url': '', 'prompt': 'open, then hold', 'seed': 1}]}))
            cuda = {name: (lambda *a, **k: None) for name in
                    ('reset_peak_memory_stats', 'synchronize', 'empty_cache')}
            cuda['max_memory_allocated'] = lambda: 0
            with patch.object(worker, 'P', root), \
                 patch.object(worker, 'WAN_CONFIGS', {'t2v-1.3B': config}), \
                 patch.object(worker.wan, 'WanT2V', return_value=pipe), \
                 patch.object(worker.iio, 'mimwrite'), \
                 patch.multiple(worker.torch.cuda, **cuda), \
                 patch.object(sys, 'argv', ['generate_sources', '--root', str(root), '--steps', '50', '--cfg', '5']):
                worker.main()
            meta = json.loads((root / 'case_n50/run.json').read_text())
            self.assertEqual(len(pipe.calls), 1)
            self.assertEqual(pipe.calls[0][1]['n_prompt'], FakePipe.sample_neg_prompt)
            self.assertEqual(meta['runtime']['negative_prompt'], pipe.calls[0][1]['n_prompt'])
            self.assertEqual(meta['runtime']['negative_prompt_policy'], 'unchanged_model_default')
            self.assertTrue(meta['runtime']['implementation_files'])
            self.assertEqual(meta['runtime']['text_len'], 512)
            self.assertEqual(meta['steps'], 50)


if __name__ == '__main__':
    unittest.main()
