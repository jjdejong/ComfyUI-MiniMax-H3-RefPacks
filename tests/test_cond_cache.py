"""Memory and disk cache of encoded H3 conditioning in the receiver.

Run with the companion ComfyUI-RefPacks checkout beside this repository.
"""
from pathlib import Path
import os
import sys
import tempfile
import types
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'ComfyUI-RefPacks' / 'tests'))
import test_refpacks as h
from test_receivers import setUpModule, MiniMaxH3VideoVAE  # noqa: F401  (setUpModule runs the shared setup)
from test_reference_sets import common


class CachingClip(h.RecordingClip):
    """A RecordingClip that looks like a ComfyUI CLIP from a file loader and counts encodes."""

    def __init__(self, weights, patches=None, hooks=None):
        super().__init__()
        self.encodes = 0
        self.cond_stage_model = torch.nn.Linear(2, 2)
        self.layer_idx = None
        self.use_clip_schedule = False
        self.tokenizer_options = {}
        self.apply_hooks_to_conds = None
        self.patcher = types.SimpleNamespace(
            cached_patcher_init=(lambda *a: None, ([weights], None, 'minimax', {})),
            patches=patches or {}, patches_uuid='p1', forced_hooks=hooks, model_options={})

    def encode_from_tokens_scheduled(self, tokens):
        self.encodes += 1
        prompt = tokens[0]
        return [[torch.full((1, 8, 5120), float(len(prompt))),
                 {"minimax_token_tags": torch.ones(8, dtype=torch.int64), "pooled_output": None}]]


class ConditioningCacheTests(unittest.TestCase):
    def setUp(self):
        self.cache = h.nodes.cond_cache
        self.cache.clear_memory()
        self.tmp = tempfile.TemporaryDirectory()
        self.weights = os.path.join(self.tmp.name, 'te.safetensors')
        Path(self.weights).write_bytes(b'weights')
        self.folders = sys.modules['folder_paths']
        self.had_user_dir = hasattr(self.folders, 'get_user_directory')
        self.folders.get_user_directory = lambda: self.tmp.name
        self.cache_dir = Path(self.tmp.name, 'bexplains-h3-refpacks', 'conditioning-cache')
        refs = common.add_pack(h.pack(name='Eve'), role='character', alias='Eve')
        self.refs = common.add_pack(h.pack(name='Stage'), refs, 'location', alias='Stage')
        self.vae = types.SimpleNamespace(first_stage_model=MiniMaxH3VideoVAE())

    def tearDown(self):
        self.cache.clear_memory()
        if not self.had_user_dir:
            del self.folders.get_user_directory
        self.tmp.cleanup()

    def run_node(self, clip, negative='', **kwargs):
        return h.nodes.BExplainsRefPackToH3().compile(
            h.FakeModel(), clip, self.refs, '<Eve> dances in <Stage>.', negative, 64, 64, 124, False, self.vae,
            log_performance=False, generation_mode='Video', **kwargs)

    def test_second_run_reuses_memory_and_attaches_fresh_references(self):
        clip = CachingClip(self.weights)
        first = self.run_node(clip)
        second = self.run_node(clip)
        self.assertEqual(clip.encodes, 2)  # positive + negative, once
        self.assertTrue(torch.equal(first[1][0][0], second[1][0][0]))
        self.assertIn('minimax_refs', second[1][0][1])
        self.assertIsNot(first[1][0][1], second[1][0][1])
        cached_positive = next(iter(self.cache._memory.values()))[0]
        self.assertNotIn('minimax_refs', cached_positive[0][1])

    def test_disk_cache_survives_a_restart(self):
        first = self.run_node(CachingClip(self.weights))
        self.assertEqual(len(list(self.cache_dir.glob('*.safetensors'))), 1)
        self.cache.clear_memory()
        clip = CachingClip(self.weights)
        second = self.run_node(clip)
        self.assertEqual(clip.encodes, 0)
        self.assertTrue(torch.equal(first[1][0][0], second[1][0][0]))
        self.assertTrue(torch.equal(first[2][0][0], second[2][0][0]))
        self.assertIsNone(second[1][0][1]['pooled_output'])
        self.assertTrue(torch.equal(second[1][0][1]['minimax_token_tags'], torch.ones(8, dtype=torch.int64)))

    def test_changed_negative_prompt_or_encoder_file_encodes_again(self):
        clip = CachingClip(self.weights)
        self.run_node(clip)
        self.run_node(clip, negative='blurry')
        self.assertEqual(clip.encodes, 4)
        st = os.stat(self.weights)
        os.utime(self.weights, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
        self.run_node(clip)
        self.assertEqual(clip.encodes, 6)

    def test_off_always_encodes(self):
        clip = CachingClip(self.weights)
        self.run_node(clip, conditioning_cache='off')
        self.run_node(clip, conditioning_cache='off')
        self.assertEqual(clip.encodes, 4)
        self.assertFalse(self.cache_dir.exists())

    def test_memory_mode_and_patched_encoder_stay_off_disk(self):
        clip = CachingClip(self.weights)
        self.run_node(clip, conditioning_cache='memory')
        patched = CachingClip(self.weights, patches={'w': [(1.0,)]})
        self.run_node(patched)
        self.run_node(patched)
        self.assertEqual(patched.encodes, 2)
        self.assertFalse(self.cache_dir.exists())

    def test_hooked_or_unknown_clip_is_not_cached(self):
        hooked = CachingClip(self.weights, hooks=object())
        self.run_node(hooked)
        self.run_node(hooked)
        self.assertEqual(hooked.encodes, 4)
        plain = h.RecordingClip()
        self.run_node(plain)
        self.assertEqual(len(self.cache._memory), 0)


if __name__ == '__main__':
    unittest.main()
