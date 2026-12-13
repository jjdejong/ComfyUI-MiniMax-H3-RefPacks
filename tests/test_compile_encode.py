"""Compile H3 Prompt + Encode H3 Prompt give the same result as RefPack to H3.

Run with the companion ComfyUI-RefPacks checkout beside this repository.
"""
from pathlib import Path
import sys
import types
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'ComfyUI-RefPacks' / 'tests'))
import test_refpacks as h
from test_receivers import setUpModule, MiniMaxH3VideoVAE, MiniMaxH3ImageVAE  # noqa: F401
from test_reference_sets import common


class CountingClip(h.RecordingClip):
    def __init__(self):
        super().__init__()
        self.encodes = 0

    def encode_from_tokens_scheduled(self, tokens):
        self.encodes += 1
        return super().encode_from_tokens_scheduled(tokens)


def shapes(samples):
    parts = getattr(samples, 'tensors', samples)
    return [tuple(t.shape) for t in (parts if isinstance(parts, (tuple, list)) else (parts,))]


class CompileEncodeTests(unittest.TestCase):
    def setUp(self):
        refs = common.add_pack(h.pack(name='Eve'), role='character', alias='Eve')
        refs = common.add_pack(h.pack(name='Stage'), refs, 'location', alias='Stage')
        self.refs = common.add_pack(h.pack(name='Unused'), refs, 'item', alias='Unused')
        self.video_vae = types.SimpleNamespace(first_stage_model=MiniMaxH3VideoVAE())
        self.image_vae = types.SimpleNamespace(first_stage_model=MiniMaxH3ImageVAE())
        self.prompt = '<Eve> dances in <Stage>.'
        self.options = dict(generation_mode='Video', use_only_referenced=True, soundscape='Rain on the roof.',
                            summary='<Eve> dances.', prompt_structure='MiniMax guide')

    def receiver(self, clip, model=None, vae=None, length=124):
        return h.nodes.BExplainsRefPackToH3().compile(
            model or h.FakeModel(), clip, self.refs, self.prompt, 'blurry', 64, 64, length, True, vae or self.video_vae,
            log_performance=False, conditioning_cache='off', **self.options)

    def split(self, clip, model=None, vae=None, length=124, model_type='auto'):
        plan, preview = h.nodes.BExplainsH3CompilePrompt().compile(
            self.refs, self.prompt, length, True, model_type=model_type, **self.options)
        result = h.nodes.BExplainsH3EncodePrompt().encode(
            model or h.FakeModel(), clip, vae or self.video_vae, plan, 'blurry', 64, 64,
            log_performance=False, conditioning_cache='off')
        return plan, preview, result

    def assert_same(self, a, b):
        self.assertTrue(torch.equal(a[1][0][0], b[1][0][0]))
        self.assertTrue(torch.equal(a[2][0][0], b[2][0][0]))
        self.assertEqual(a[1][0][1]['minimax_prompt'] if 'minimax_prompt' in a[1][0][1] else None,
                         b[1][0][1]['minimax_prompt'] if 'minimax_prompt' in b[1][0][1] else None)
        self.assertEqual(len(a[1][0][1]['minimax_refs']), len(b[1][0][1]['minimax_refs']))
        self.assertEqual(shapes(a[3]['samples']), shapes(b[3]['samples']))
        self.assertEqual(a[4], b[4])

    def test_compile_runs_no_encoder_and_previews_the_receiver_prompt(self):
        clip = CountingClip()
        plan, preview, _ = self.split(clip)
        self.assertEqual(clip.encodes, 2)  # only the encode node encodes
        whole = self.receiver(CountingClip())
        self.assertTrue(whole[4].startswith(preview.split('\ncanvas:')[0].split('\n\nGeneration mode')[0]))
        self.assertIn(plan['compiled'], whole[4])
        self.assertIn('Rain on the roof.', preview)
        self.assertNotIn('Unused', plan['compiled'])

    def test_compile_node_alone_does_not_tokenize(self):
        clip = CountingClip()
        h.nodes.BExplainsH3CompilePrompt().compile(self.refs, self.prompt, 124, True, **self.options)
        self.assertEqual(clip.calls, [])

    def test_video_split_matches_the_receiver(self):
        self.assert_same(self.receiver(h.RecordingClip()), self.split(h.RecordingClip())[2])

    def test_image_model_split_matches_the_receiver(self):
        self.options['generation_mode'] = 'Auto'
        self.options.pop('soundscape'); self.options.pop('summary')
        args = dict(model=h.FakeModel(image=True), vae=self.image_vae, length=2)
        self.assert_same(self.receiver(h.RecordingClip(), **args), self.split(h.RecordingClip(), **args)[2])

    def test_stills_with_the_video_model_recompile_for_it(self):
        self.options['generation_mode'] = 'Auto'
        plan, _, result = self.split(h.RecordingClip(), length=1)
        self.assertEqual(plan['task'], 'h3_image')
        self.assertIn('recompiled for h3_video', result[4])
        self.assert_same(self.receiver(h.RecordingClip(), length=1),
                         self.split(h.RecordingClip(), length=1, model_type='H3 Video (Ref2VA)')[2])

    def test_compile_errors_without_a_model(self):
        self.prompt = '<Eve> dances in <Nowhere>.'
        with self.assertRaisesRegex(ValueError, 'missing <Nowhere>'):
            h.nodes.BExplainsH3CompilePrompt().compile(self.refs, self.prompt, 124, True, **self.options)

    def test_node_registration(self):
        for name in ('BExplainsH3CompilePrompt', 'BExplainsH3EncodePrompt'):
            self.assertIn(name, h.nodes.NODE_CLASS_MAPPINGS)
            self.assertIn(name, h.nodes.NODE_DISPLAY_NAME_MAPPINGS)
        compile_inputs = h.nodes.BExplainsH3CompilePrompt.INPUT_TYPES()
        self.assertNotIn('clip', compile_inputs['required'])
        self.assertIn('soundscape', compile_inputs['optional'])
        self.assertIn('h3_prompt', h.nodes.BExplainsH3EncodePrompt.INPUT_TYPES()['required'])


if __name__ == '__main__':
    unittest.main()
