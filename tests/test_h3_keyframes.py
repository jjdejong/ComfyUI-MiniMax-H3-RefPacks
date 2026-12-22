"""The keyframe role, laid out as MiniMax's reference-mode guide asks for concrete frame anchors."""
from pathlib import Path
import sys
import types
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'ComfyUI-RefPacks' / 'tests'))
import test_refpacks as h
from test_receivers import setUpModule, MiniMaxH3VideoVAE  # noqa: F401  (setUpModule runs the shared setup)
from test_reference_sets import common
from test_guide_format import add_role, section
from test_h3_image_labels import set_labels

GUIDE = 'MiniMax guide'
PROMPT = 'Warm light. [Shot 1] <Eve> walks to the window. [Shot 2] At 00:03.000, the shot cuts to <Eve> at the table. She sits down.'


def scene(labels='first: a woman at the window\nlast of shot 2', character=True):
    refs = common.add_pack(h.pack(name='Eve'), None, 'character', alias='Eve') if character else None
    frames = set_labels(h.pack(name='Frames', count=len(labels.splitlines())), labels)
    return add_role(frames, refs, 'keyframe', alias='Frames')


def compile_(refs=None, prompt=PROMPT, structure=GUIDE, **kwargs):
    return h.core.assemble(refs or scene(), prompt, 'h3_video', prompt_structure=structure, **kwargs)[0]


class KeyframeTests(unittest.TestCase):
    def test_definitions_are_standalone_pictures(self):
        definitions = section(compile_(), 'subject_definitions').splitlines()
        self.assertEqual(definitions[1:], ['<Picture 2> is the first frame of [Shot 1], showing a woman at the window.',
                                           '<Picture 3> is the last frame of [Shot 2].'])

    def test_retention_and_task_tag(self):
        text = compile_()
        self.assertEqual(section(text, 'retention_analysis').splitlines()[1:], [
            '<Picture 2> ([Shot 1] first frame): fully_preserved - its composition, framing, subject positions and appearance.',
            '<Picture 3> ([Shot 2] last frame): fully_preserved - its composition, framing, subject positions and appearance.'])
        self.assertTrue(section(text, 'summary').startswith('[keyframe completion + reference generation] '))
        self.assertTrue(section(compile_(continuation='extend'), 'summary').startswith(
            '[video continuation + keyframe completion + reference generation] '))
        only = compile_(scene(character=False), 'A quiet room. [Shot 2] At 00:02.000, the light dims.')
        self.assertTrue(section(only, 'summary').startswith('[keyframe completion] '))

    def test_anchor_sentences_open_or_close_their_shots(self):
        self.assertEqual(section(compile_(), 'detailed_description'),
                         'Warm light. [Shot 1] The shot begins from <Picture 2>. <Subject 1> walks to the window. '
                         '[Shot 2] At 00:03.000, the shot cuts to <Subject 1> at the table. She sits down. The shot ends on <Picture 3>.')
        text = compile_(scene('first of shot 2\nkeyframe'), PROMPT)
        self.assertEqual(section(text, 'detailed_description'),
                         'Warm light. [Shot 1] <Subject 1> walks to the window. The shot\'s keyframe corresponds to <Picture 3>. '
                         '[Shot 2] At 00:03.000, the shot cuts to <Subject 1> at the table. The shot begins from <Picture 2>. She sits down.')
        self.assertEqual(section(compile_(scene('first\nlast'), '<Eve> waves.'), 'detailed_description'),
                         'The shot begins from <Picture 2>. <Subject 1> waves. The shot ends on <Picture 3>.')

    def test_the_summary_does_not_get_the_anchor_sentences(self):
        self.assertNotIn('The shot begins', section(compile_(), 'summary'))
        self.assertNotIn('The shot begins', section(compile_(structure='legacy'), 'summary'))

    def test_a_picture_named_in_the_prompt_is_not_anchored_again(self):
        prompt = '[Shot 1] <Eve> walks to the window, ending on <Frames>. [Shot 2] At 00:03.000, she sits down on <Keyframe 1>.'
        text = section(compile_(prompt=prompt), 'detailed_description')
        self.assertIn('ending on <Picture 2> and <Picture 3>.', text)
        self.assertIn('sits down on <Picture 2> and <Picture 3>.', text)
        self.assertNotIn('The shot', text)

    def test_legacy_structure(self):
        text = compile_(structure='legacy')
        self.assertIn('<Picture 2> is the first frame of [Shot 1], showing a woman at the window.', text)
        self.assertEqual(section(text, 'retention_analysis').splitlines()[1:],
                         ['<Picture 2>: reproduce as the first frame of [Shot 1].',
                          '<Picture 3>: reproduce as the last frame of [Shot 2].'])
        self.assertIn('The shot begins from <Picture 2>.', section(text, 'detailed_description'))

    def test_errors(self):
        with self.assertRaisesRegex(ValueError, r'belongs to \[Shot 3\]'):
            compile_(scene('last of shot 3'))
        with self.assertRaisesRegex(ValueError, 'label each image with its position'):
            compile_(scene('front view'))
        with self.assertRaisesRegex(ValueError, 'label each image with its position'):
            compile_(add_role(h.pack(name='Frames'), None, 'keyframe'), 'A room.')
        with self.assertRaisesRegex(ValueError, 'Remove them for H3 Image'):
            h.core.assemble(scene(), '<Eve> waves.', 'h3_image', prompt_structure=GUIDE)

    def test_filtering_keeps_keyframes_and_the_nodes_agree(self):
        vae = types.SimpleNamespace(first_stage_model=MiniMaxH3VideoVAE())
        clip = h.RecordingClip()
        h.nodes.BExplainsRefPackToH3().compile(
            h.FakeModel(), clip, scene(), PROMPT, '', 64, 64, 124, False, vae, log_performance=False,
            generation_mode='Video', prompt_structure=GUIDE, use_only_referenced=True)
        self.assertIn('<Picture 3> is the last frame of [Shot 2].', clip.calls[0][0])
        out = h.nodes.BExplainsInspectRefPacks().inspect(scene(), prompt=PROMPT, auto_outfit=False,
                                                          use_only_referenced=True, prompt_structure=GUIDE)
        self.assertEqual(out['result'][2], clip.calls[0][0])
        self.assertIn('<Frames> -> <Keyframe 1> -> <Picture 2>, <Picture 3>', out['result'][1])
        self.assertIn('| keyframe 1 | label: last of shot 2', out['result'][1])


if __name__ == '__main__':
    unittest.main()
