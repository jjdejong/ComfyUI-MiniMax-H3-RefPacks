"""Soundscape and music sections of compiled H3 video prompts.

Run with the companion ComfyUI-RefPacks checkout beside this repository.
"""
from pathlib import Path
import sys
import types
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'ComfyUI-RefPacks' / 'tests'))
import test_refpacks as h
from test_receivers import setUpModule, MiniMaxH3VideoVAE  # noqa: F401  (setUpModule runs the shared setup)
from test_reference_sets import common


def section(compiled, name):
    """Text of one compiled H3 section, up to the next blank line."""
    return compiled.split(f"{name}:\n", 1)[1].split("\n\n", 1)[0]


class SoundscapeTests(unittest.TestCase):
    def setUp(self):
        refs = common.add_pack(h.pack(name='Eve'), role='character', alias='Eve')
        self.refs = common.add_pack(h.pack(name='Stage'), refs, 'location', alias='Stage')
        self.vae = types.SimpleNamespace(first_stage_model=MiniMaxH3VideoVAE())

    def encode(self, prompt, references=None, **kwargs):
        """Run the real receiver; return the positive text the encoder received and the result."""
        clip = h.RecordingClip()
        result = h.nodes.BExplainsRefPackToH3().compile(
            h.FakeModel(), clip, references or self.refs, prompt, '', 64, 64, 124, False, self.vae,
            log_performance=False, generation_mode='Video', **kwargs)
        return clip.calls[0][0], result

    def test_default_soundscape_asks_for_non_verbal_sounds(self):
        text, _ = self.encode('<Eve> dances in <Stage>.')
        self.assertEqual(section(text, 'overall_soundscape'), h.core.DEFAULT_SOUNDSCAPE)
        self.assertIn('breathing', h.core.DEFAULT_SOUNDSCAPE)
        self.assertIn('No speech.', h.core.DEFAULT_SOUNDSCAPE)
        self.assertEqual(section(text, 'non_diegetic_music'), 'N/A')
        self.assertNotIn('music', section(text, 'non_diegetic_music').lower())

    def test_default_soundscape_drops_no_speech_when_the_prompt_has_dialogue(self):
        text, _ = self.encode('<Eve> (S1) turns and says, <d>[English] Shall we dance?</d> She smiles.')
        self.assertEqual(section(text, 'overall_soundscape'), h.core.DEFAULT_SOUNDSCAPE_WITH_DIALOGUE)
        self.assertNotIn('speech', section(text, 'overall_soundscape'))
        self.assertNotIn('Shall we dance', section(text, 'overall_soundscape'))
        self.assertIn('<d>[English] Shall we dance?</d>', section(text, 'detailed_description'))

    def test_custom_sections_resolve_aliases_case_insensitively(self):
        text, _ = self.encode('<Eve> dances in <Stage>.',
                              soundscape='Soles scuff the floor; <eve> breathes harder. No speech.',
                              music='A slow bandoneon tango.')
        self.assertEqual(section(text, 'overall_soundscape'),
                         'Soles scuff the floor; <Subject 1> breathes harder. No speech.')
        self.assertEqual(section(text, 'non_diegetic_music'), 'A slow bandoneon tango.')
        # The sentinels that carry the sections through alias resolution never reach the encoder.
        self.assertNotIn('␞', text)

    def test_whitespace_only_sections_keep_the_defaults(self):
        text, _ = self.encode('<Eve> dances in <Stage>.', soundscape='  \n', music='\t')
        self.assertEqual(section(text, 'overall_soundscape'), h.core.DEFAULT_SOUNDSCAPE)
        self.assertEqual(section(text, 'non_diegetic_music'), 'N/A')

    def test_unknown_tag_in_soundscape_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'missing <Adam>'):
            self.encode('<Eve> dances.', soundscape='<Adam> claps.')

    def test_filtering_keeps_packs_named_only_in_the_soundscape(self):
        _, kept = self.encode('<Eve> dances.', soundscape='Footsteps echo across <Stage>.',
                              use_only_referenced=True)
        _, dropped = self.encode('<Eve> dances.', use_only_referenced=True)
        self.assertEqual(len(kept[1][0][1]['minimax_refs']), 2)
        self.assertEqual(len(dropped[1][0][1]['minimax_refs']), 1)

    def test_raw_prompts_ignore_the_sections(self):
        raw = 'subject_definitions:\n<Subject 1> is the woman in <Picture 1>.\n\noverall_soundscape:\nRain.\n'
        text, _ = self.encode(raw, allow_raw_prompt=True, soundscape='Thunder.', music='Drums.')
        self.assertEqual(text, raw)

    def test_audio_references_keep_their_default_unless_overridden(self):
        refs = common.add_pack(h.audio_pack(), self.refs, 'audio')
        text, _ = self.encode('<Eve> sings along with <Audio 1>.', references=refs)
        self.assertEqual(section(text, 'overall_soundscape'),
                         'Follow the shot instruction for referenced audio, speech and music.')
        text, _ = self.encode('<Eve> sings along with <Audio 1>.', references=refs, soundscape='A hushed hall.')
        self.assertEqual(section(text, 'overall_soundscape'), 'A hushed hall.')

    def test_inspector_preview_matches_the_receiver(self):
        kwargs = dict(soundscape='<Eve> breathes.', music='Strings.')
        text, _ = self.encode('<Eve> dances in <Stage>.', **kwargs)
        out = h.nodes.BExplainsInspectRefPacks().inspect(self.refs, prompt='<Eve> dances in <Stage>.',
                                                         auto_outfit=False, **kwargs)
        self.assertEqual(out['result'][2], text)

    def test_image_prompts_have_no_sound_sections(self):
        compiled = h.core.assemble(self.refs, '<Eve> poses in <Stage>.', 'h3_image', soundscape='Wind.')[0]
        self.assertNotIn('overall_soundscape', compiled)
        self.assertNotIn('Wind.', compiled)


if __name__ == '__main__':
    unittest.main()
