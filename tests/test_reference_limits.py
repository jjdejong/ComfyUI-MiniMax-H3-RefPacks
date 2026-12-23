"""Warning when a shot exceeds MiniMax's documented H3 video reference limits.

Run with the companion ComfyUI-RefPacks checkout beside this repository.
"""
from pathlib import Path
import sys
import types
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'ComfyUI-RefPacks' / 'tests'))
import test_refpacks as h
from test_receivers import setUpModule, MiniMaxH3VideoVAE  # noqa: F401
from test_reference_sets import common


def entries(kind, count, **details):
    return {'groups': [{'entries': [dict({'kind': kind}, **details) for _ in range(count)]}]}


def pictures(*names):
    refs = None
    for name in names:
        refs = common.add_pack(h.pack(name=name), refs, 'character', alias=name)
    return refs


class LimitTests(unittest.TestCase):
    def warning(self, *args, **kwargs):
        return h.core.reference_limit_warning(entries(*args, **kwargs))

    def test_counts_at_and_above_each_limit(self):
        for kind, limit, noun in (('image', 9, 'pictures'), ('video', 3, 'videos'), ('audio', 3, 'audio clips')):
            self.assertEqual(self.warning(kind, limit, frame_count=5), '')
            self.assertIn(f'{limit + 1} {noun} (limit {limit})', self.warning(kind, limit + 1, frame_count=5))

    def test_video_seconds_are_a_total(self):
        self.assertEqual(self.warning('video', 1, frame_count=362), '')
        self.assertIn('15.8 seconds', self.warning('video', 1, frame_count=379))
        self.assertIn('16.3 seconds', self.warning('video', 2, frame_count=196))

    def test_padding_is_not_counted_and_missing_frame_count_uses_the_latent(self):
        self.assertEqual(self.warning('video', 3, frame_count=124, original_resampled_frames=120), '')
        self.assertIn('15.8 seconds', self.warning('video', 1, latent=torch.zeros(1, 24, 112, 1, 1)))


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.names = [f'P{i}' for i in range(10)]
        self.refs = pictures(*self.names)
        self.all = ' and '.join(f'<{n}>' for n in self.names) + ' dance.'

    def compile(self, prompt, model='h3_video', only=True):
        return h.nodes.compile_h3_prompt(model, self.refs, prompt, 5, True, use_only_referenced=only)

    def test_receiver_report_warns_and_keeps_every_reference(self):
        vae = types.SimpleNamespace(first_stage_model=MiniMaxH3VideoVAE())
        clip = h.RecordingClip()
        result = h.nodes.BExplainsRefPackToH3().compile(h.FakeModel(), clip, self.refs, self.all, '', 64, 64, 5, True, vae,
                                                        log_performance=False, conditioning_cache='off')
        self.assertTrue(result[4].startswith('WARNING: '))
        self.assertIn('10 pictures (limit 9)', result[4])
        self.assertNotIn('WARNING', clip.calls[0][0])
        self.assertEqual(len(result[1][0][1]['minimax_refs']), 10)

    def test_only_selected_groups_count(self):
        self.assertNotIn('WARNING', self.compile('<P0> dances.')['mapping'])
        self.assertIn('WARNING', self.compile('<P0> dances.', only=False)['mapping'])

    def test_image_model_has_no_warning(self):
        plan = h.nodes.compile_h3_prompt('h3_image', self.refs, self.all, 1, True)
        self.assertNotIn('WARNING', plan['mapping'])

    def test_inspector(self):
        inspect = h.nodes.BExplainsInspectRefPacks().inspect
        shown = inspect(self.refs)
        self.assertTrue(shown['ui']['text'][0].startswith('WARNING: '))
        self.assertIn('10 pictures (limit 9)', shown['result'][1])
        self.assertNotIn('Video length', shown['result'][1])
        self.assertNotIn('WARNING', inspect(self.refs, prompt_format='H3 Image')['result'][1])
        self.assertNotIn('WARNING', inspect(self.refs, '<P0> dances.', use_only_referenced=True)['result'][1])


if __name__ == '__main__':
    unittest.main()
