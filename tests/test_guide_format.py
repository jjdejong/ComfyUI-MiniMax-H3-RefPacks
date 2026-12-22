"""The "MiniMax guide" prompt structure: task-tagged summary, retention markers, continuation.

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

GUIDE = 'MiniMax guide'
PROMPT = '<Eve> and <Adam> walk onto <Stage> and take the pose of <Tango>.'


def section(compiled, name):
    """Text of one compiled H3 section, up to the next section header."""
    body = compiled.split(f"{name}:\n", 1)[1]
    for header in ('\n\nsummary:', '\n\nretention_analysis:', '\n\ndetailed_description:',
                   '\n\noverall_soundscape:', '\n\nnon_diegetic_music:', '\n\ndescription:'):
        body = body.split(header, 1)[0]
    return body


def add_role(pack, references, role, alias=''):
    """add_pack, also for a role the shared package beside this checkout does not offer yet."""
    if role in common.ROLES:
        return common.add_pack(pack, references, role, alias=alias)
    number = 1 + sum(g['role'] == role for g in (references or {}).get('groups', []))
    result = common.add_pack(pack, references, 'reference', alias=alias)
    result['groups'][-1].update(role=role, role_id=number)
    return result


def tango_refs():
    refs = add_role(h.pack(name='Tango', count=2), None, 'pose', alias='Tango')
    refs = common.add_pack(h.pack(name='Eve', count=3), refs, 'character', alias='Eve')
    refs = common.add_pack(h.pack(name='Adam', count=3), refs, 'character', alias='Adam')
    return common.add_pack(h.pack(name='Stage', count=2), refs, 'location', alias='Stage')


def guide(prompt=PROMPT, refs=None, task='h3_video', **kwargs):
    return h.core.assemble(refs or tango_refs(), prompt, task, prompt_structure=GUIDE, **kwargs)[0]


class GuideStructureTests(unittest.TestCase):
    def setUp(self):
        self.vae = types.SimpleNamespace(first_stage_model=MiniMaxH3VideoVAE())

    def encode(self, prompt=PROMPT, references=None, **kwargs):
        """Run the real receiver; return the positive text the encoder received."""
        clip = h.RecordingClip()
        h.nodes.BExplainsRefPackToH3().compile(
            h.FakeModel(), clip, references or tango_refs(), prompt, '', 64, 64, 124, False, self.vae,
            log_performance=False, generation_mode='Video', **kwargs)
        return clip.calls[0][0]

    def test_legacy_stays_the_default_of_the_python_api(self):
        refs = tango_refs()
        default = h.core.assemble(refs, PROMPT, 'h3_video')[0]
        self.assertEqual(default, h.core.assemble(refs, PROMPT, 'h3_video', prompt_structure='legacy')[0])
        self.assertNotIn('fully_preserved', default)
        self.assertEqual(section(default, 'summary'), section(default, 'detailed_description'))
        # the pose role also works in the legacy layout, as its pictures
        self.assertIn('take the pose of <Picture 1> and <Picture 2>.', default)
        self.assertIn('<Picture 1> and <Picture 2> supplies a body pose to transfer', default)

    def test_nodes_default_to_the_guide_and_append_their_widgets(self):
        for node in (h.nodes.BExplainsRefPackToH3, h.nodes.BExplainsInspectRefPacks):
            optional = node.INPUT_TYPES()['optional']
            names = list(optional)
            self.assertEqual(names[names.index('music') + 1:], ['summary', 'prompt_structure', 'continuation'])
            self.assertEqual(optional['prompt_structure'][1]['default'], GUIDE)
            self.assertEqual(optional['continuation'][1]['default'], 'none')

    def test_every_reused_visual_is_a_subject(self):
        text = guide()
        definitions = section(text, 'subject_definitions').splitlines()
        self.assertEqual([line.split(' is ', 1)[0] for line in definitions],
                         ['<Subject 1>', '<Subject 2>', '<Subject 3>', '<Subject 4>'])
        self.assertIn('<Subject 3> is the location shown in <Picture 9> and <Picture 10>', text)
        self.assertIn('<Subject 4> is the body pose shown in <Picture 1> and <Picture 2>: body arrangement', text)
        self.assertEqual(section(text, 'detailed_description'),
                         '<Subject 1> and <Subject 2> walk onto <Subject 3> and take the pose of <Subject 4>.')

    def test_retention_markers(self):
        lines = section(guide(), 'retention_analysis').splitlines()
        self.assertEqual(lines, [
            '<Subject 1> (appears in [Shot 1]): fully_preserved - identity, face, hair and body proportions.',
            '<Subject 2> (appears in [Shot 1]): fully_preserved - identity, face, hair and body proportions.',
            '<Subject 3> (appears in [Shot 1]): fully_preserved - environment and architecture.',
            '<Subject 4> (transferred to <Subject 1> and <Subject 2> in [Shot 1]): attribute_transfer - '
            'the pose only; the targets keep their defined identities and physiques.',
        ])

    def test_shots_come_from_the_tags_in_each_shot(self):
        prompt = ('Warm stage light. [Shot 1] <Eve> waits on <Stage>. [Shot 2] At 00:03.000, <Adam> enters. '
                  '[Shot 3] At 00:06.000, <Eve> and <Adam> take the pose of <Tango>.')
        lines = section(guide(prompt), 'retention_analysis')
        self.assertIn('<Subject 1> (appears in [Shot 1], [Shot 3])', lines)
        self.assertIn('<Subject 2> (appears in [Shot 2], [Shot 3])', lines)
        self.assertIn('<Subject 4> (transferred to <Subject 1> and <Subject 2> in [Shot 3])', lines)

    def test_summary_gets_the_task_tag_and_resolves_aliases(self):
        text = guide(summary='<eve> and <Adam> dance a tango.')
        self.assertEqual(section(text, 'summary'), '[reference generation] <Subject 1> and <Subject 2> dance a tango.')
        self.assertEqual(section(text, 'detailed_description'), guide().split('detailed_description:\n')[1].split('\n\n')[0])

    def test_empty_summary_uses_the_prompt_and_a_leading_shot_marker_is_not_a_tag(self):
        self.assertEqual(section(guide(), 'summary'), '[reference generation] ' + section(guide(), 'detailed_description'))
        text = guide('[Shot 1] <Eve> dances.')
        self.assertTrue(section(text, 'summary').startswith('[reference generation] [Shot 1]'))

    def test_empty_summary_leaves_the_dialogue_to_the_description(self):
        prompt = ('<Eve> (S1) turns to <Adam> and says, <d>[English] Shall we dance?</d> '
                  '<Adam> (S2) answers: <d>[English] Always.</d>, then leads her onto <Stage>.')
        for structure in (GUIDE, 'legacy'):
            compiled = h.core.assemble(tango_refs(), prompt, 'h3_video', prompt_structure=structure)[0]
            summary = section(compiled, 'summary')
            self.assertNotIn('<d>', summary)
            self.assertNotIn('Shall we dance', summary)
            self.assertIn('<Subject 1> (S1) turns to <Subject 2> and says. <Subject 2> (S2) answers, then leads her', summary)
            self.assertIn('<d>[English] Shall we dance?</d>', section(compiled, 'detailed_description'))
        # a summary written by the user is kept as written
        self.assertIn('They talk.', section(guide(prompt, summary='They talk.'), 'summary'))

    def test_a_tag_written_by_the_user_replaces_the_automatic_one(self):
        text = guide(summary='[keyframe completion + reference generation] <Eve> ends on the final pose.',
                     continuation='extend')
        self.assertEqual(section(text, 'summary'),
                         '[keyframe completion + reference generation] <Subject 1> ends on the final pose.')

    def test_continuation_tag_and_opening_sentence(self):
        for mode, words in (('extend', 'opening frames are already fixed'),
                            ('prepend', 'closing frames are already fixed'),
                            ('bridge', 'opening and closing frames are already fixed')):
            text = guide(continuation=mode)
            self.assertTrue(section(text, 'summary').startswith('[video continuation + reference generation] '))
            detailed = section(text, 'detailed_description')
            self.assertIn(words, detailed.split('\n\n')[0])
            self.assertTrue(detailed.endswith(guide().split('detailed_description:\n')[1].split('\n\n')[0]))
        self.assertNotIn('already fixed', h.core.assemble(tango_refs(), PROMPT, 'h3_video', continuation='extend')[0])

    def test_receiver_passes_the_continuation_and_rejects_unknown_modes(self):
        self.assertIn('[video continuation + reference generation]',
                      self.encode(prompt_structure=GUIDE, continuation='prepend'))
        self.assertNotIn('video continuation', self.encode(prompt_structure=GUIDE))
        with self.assertRaisesRegex(ValueError, 'Continuation must be'):
            self.encode(prompt_structure=GUIDE, continuation='sideways')

    def test_outfit_style_motion_and_audio(self):
        refs = common.add_pack(h.pack(name='Mai'), None, 'character', alias='Mai')
        refs = common.add_pack(h.pack(name='Dress'), refs, 'outfit')
        refs = common.add_pack(h.pack(name='Painting'), refs, 'style')
        refs = common.add_pack(h.pack('video', name='Steps'), refs, 'motion')
        refs = common.add_pack(h.audio_pack(), refs, 'audio')
        text = guide('<Mai> dances like <Motion 1> in the style of <Style 1>, to <Audio 1>.', refs)
        self.assertIn('<Subject 2> is the outfit shown in <Picture 2>. It defines clothing only', text)
        self.assertIn('<Subject 3> is the visual style shown in <Picture 3>', text)
        self.assertIn('<Subject 4> is the motion in <Video 1>', text)
        self.assertIn('<Subject 1> dances like <Subject 4> in the style of <Subject 3>, to <Audio 1>, wearing the outfit <Subject 2>.',
                      section(text, 'detailed_description'))
        lines = section(text, 'retention_analysis')
        self.assertIn('<Subject 2> (transferred to <Subject 1> in [Shot 1]): attribute_transfer - the clothing only; '
                      'the target keeps its defined identity and physique.', lines)
        self.assertIn('<Subject 3> (applied to the whole video): attribute_transfer', lines)
        self.assertIn('<Subject 4> (transferred to <Subject 1> in [Shot 1]): attribute_transfer - the motion only', lines)
        self.assertIn('<Audio 1>: reference - used as described in the shot instruction.', lines)
        self.assertTrue(section(text, 'summary').startswith('[reference generation + audio reference] '))

    def couple(self, outfits):
        refs = common.add_pack(h.pack(name='Eve'), None, 'character', alias='Eve')
        refs = common.add_pack(h.pack(name='Adam'), refs, 'character', alias='Adam')
        for i in range(outfits):
            refs = common.add_pack(h.pack(name=f'Dress{i}'), refs, 'outfit')
        return refs

    def test_an_outfit_goes_to_the_characters_in_its_sentence(self):
        prompt = '<Eve> enters wearing <Outfit 2>. <Adam> follows. [Shot 2] At 00:03.000, <Adam> puts on <Outfit 1>.'
        for auto in (True, False):
            lines = section(guide(prompt, self.couple(2), auto_outfit=auto), 'retention_analysis')
            self.assertIn('<Subject 3> (transferred to <Subject 2> in [Shot 2]): attribute_transfer - the clothing only; '
                          'the target keeps its defined identity and physique.', lines)
            self.assertIn('<Subject 4> (transferred to <Subject 1> in [Shot 1])', lines)
        lines = section(guide('<Eve> and <Adam> dance in <Outfit 1>.', self.couple(1)), 'retention_analysis')
        self.assertIn('<Subject 3> (transferred to <Subject 1> and <Subject 2> in [Shot 1])', lines)
        # the summary counts too
        lines = section(guide('<Eve> and <Adam> dance.', self.couple(1), summary='<Adam> dances in <Outfit 1>.'),
                        'retention_analysis')
        self.assertIn('<Subject 3> (transferred to <Subject 2> in [Shot 1])', lines)

    def test_an_unnamed_outfit_is_not_assigned_and_auto_outfit_needs_one_wearer(self):
        for auto in (True, False):  # Auto Outfit leaves two possible wearers alone
            text = guide('<Eve> and <Adam> dance.', self.couple(1), auto_outfit=auto)
            self.assertNotIn('wearing', section(text, 'detailed_description'))
            self.assertIn('<Subject 3> (not assigned in the shot instruction): attribute_transfer - the clothing only, '
                          'applied only where the shot instruction asks for it.', section(text, 'retention_analysis'))
        refs = common.add_pack(h.pack(name='Eve'), None, 'character', alias='Eve')
        refs = common.add_pack(h.pack(name='Dress'), refs, 'outfit')
        self.assertIn('<Subject 2> (not assigned in the shot instruction)',
                      section(guide('<Eve> dances.', refs, auto_outfit=False), 'retention_analysis'))
        # filtering drops an outfit the prompt does not name
        text = h.core.assemble(*h.core.select_references(self.couple(1), '<Eve> and <Adam> dance.', True)[:2],
                               'h3_video', prompt_structure=GUIDE)[0]
        self.assertNotIn('outfit', text)

    def test_unknown_tag_in_summary_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'missing <Ghost>'):
            guide(summary='<Ghost> watches.')

    def test_filtering_keeps_packs_named_only_in_the_summary(self):
        text = self.encode('<Eve> and <Adam> dance.', prompt_structure=GUIDE, use_only_referenced=True,
                           summary='<Eve> and <Adam> dance on <Stage>.')
        self.assertIn('is the location shown in', text)
        self.assertNotIn('body pose', text)

    def test_inspector_matches_the_receiver_and_maps_new_subjects(self):
        kwargs = dict(summary='<Eve> and <Adam> dance.', prompt_structure=GUIDE, continuation='bridge')
        text = self.encode(**kwargs)
        out = h.nodes.BExplainsInspectRefPacks().inspect(tango_refs(), prompt=PROMPT, auto_outfit=False, **kwargs)
        self.assertEqual(out['result'][2], text)
        self.assertIn('<Tango> -> <Pose 1> -> <Subject 4> -> <Picture 1>, <Picture 2>', out['result'][1])
        self.assertIn('<Stage> -> <Location 1> -> <Subject 3> -> <Picture 9>, <Picture 10>', out['result'][1])

    def test_general_reference_and_picture_groups(self):
        refs = common.add_pack(h.pack(name='Props', count=2), tango_refs(), 'reference')
        refs = common.add_pack(h.pack(name='Card', count=1), refs, 'reference')
        # set by hand: 'picture' needs shared RefPacks 1.4.2, and the compiler must accept it either way
        refs['groups'][-1]['role'] = 'picture'
        text = guide('<Eve> holds <Reference 1>.', refs, summary='<Eve> and <Reference 1>.',
                     soundscape='The rattle of <Reference 1>.')
        for name in ('summary', 'detailed_description', 'overall_soundscape'):
            self.assertIn('<Picture 11> and <Picture 12>', section(text, name))
        self.assertNotIn('<Reference', text)
        self.assertIn('<Picture 11> and <Picture 12> is a general reference', text)
        self.assertIn('<Picture 13> is a general reference', text)
        with self.assertRaisesRegex(ValueError, 'missing <Reference 5>'):
            guide('<Eve> holds <Reference 5>.', refs)
        filtered = self.encode('<Eve> holds <Reference 1>.', refs, prompt_structure=GUIDE, use_only_referenced=True)
        self.assertIn('<Picture 4> and <Picture 5> is a general reference', filtered)
        self.assertNotIn('<Picture 6>', filtered)

    def test_image_prompts_use_the_subjects_but_no_video_sections(self):
        text = guide(task='h3_image', summary='A tango.', continuation='extend')
        self.assertIn('<Subject 3> is the location shown in', text)
        self.assertNotIn('summary:', text)
        self.assertNotIn('already fixed', text)

    def test_raw_prompts_ignore_the_new_inputs(self):
        raw = 'subject_definitions:\n<Subject 1> is the woman in <Picture 1>.\n\nsummary:\nA dance.\n'
        self.assertEqual(self.encode(raw, allow_raw_prompt=True, summary='Ignored.', prompt_structure=GUIDE,
                                     continuation='extend'), raw)


if __name__ == '__main__':
    unittest.main()
