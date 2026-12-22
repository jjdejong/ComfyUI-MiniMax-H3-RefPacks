"""Pack aliases in raw structured prompts resolve to native H3 labels; nothing else changes.

Run with the companion ComfyUI-RefPacks checkout beside this repository.
"""
from pathlib import Path
import sys
import types
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'ComfyUI-RefPacks' / 'tests'))
import test_refpacks as h
from test_receivers import setUpModule, MiniMaxH3VideoVAE  # noqa: F401
from test_reference_sets import common

RAW = ("subject_definitions:\n<Eve> is the woman in <Picture 1>.\n\n"
       "summary:\n<eve> waits in <Room>, wearing <Outfit 1>. <d>[English] Hello.</d>\n\n"
       "detailed_description:\n<Eve> turns.  \n")


class RawAliasTests(unittest.TestCase):
    def setUp(self):
        refs = common.add_pack(h.pack(name='Eve'), role='character', alias='Eve')
        refs = common.add_pack(h.pack(name='Room'), refs, 'location', alias='Room')
        self.refs = common.add_pack(h.pack(name='dress'), refs, 'outfit')

    def test_aliases_resolve_and_the_rest_stays_verbatim(self):
        for task in ('h3_image', 'h3_video'):
            references, prompt, report = h.core.select_references(self.refs, RAW)
            compiled = h.core.assemble(references, prompt, task, allow_raw_prompt=True)[0]
            self.assertEqual(compiled, RAW.replace('<Eve>', '<Subject 1>').replace('<eve>', '<Subject 1>').replace('<Room>', '<Picture 2>'))
            self.assertIn('<Outfit 1>', compiled)
            self.assertIn('<d>[English] Hello.</d>', compiled)
            self.assertIn('<Eve> -> <Subject 1>', report)
            self.assertIn('<Room> -> <Picture 2>', report)

    def test_receiver_encodes_the_resolved_raw_prompt(self):
        clip = h.RecordingClip()
        vae = types.SimpleNamespace(first_stage_model=MiniMaxH3VideoVAE())
        result = h.nodes.BExplainsRefPackToH3().compile(h.FakeModel(), clip, self.refs, RAW, '', 64, 64, 5, True, vae,
                                                        log_performance=False, allow_raw_prompt=True, conditioning_cache='off')
        self.assertTrue(clip.calls[0][0].startswith('subject_definitions:\n<Subject 1> is the woman in <Picture 1>.'))
        self.assertIn('Aliases resolved in the raw prompt', result[4])

    def test_unknown_tags_and_prompts_without_aliases_are_untouched(self):
        raw = 'summary:\n<Nobody> and <Subject 9> in <Picture 7>.'
        self.assertEqual(h.core.select_references(self.refs, raw)[1], raw)


if __name__ == '__main__':
    unittest.main()


class RawSelectionTests(unittest.TestCase):
    """Use only referenced with a raw prompt: alias-only prompts are filtered, numbered tags are refused."""

    def setUp(self):
        refs = common.add_pack(h.pack(name='Eve'), role='character', alias='Eve')
        refs = common.add_pack(h.pack(name='Adam'), refs, 'character', alias='Adam')
        self.refs = common.add_pack(h.pack(name='Room'), refs, 'location', alias='Room')

    def test_unused_packs_drop_and_aliases_renumber(self):
        raw = "summary:\n<Eve> dances in <Room>. <d>[English] Hi.</d>\n"
        references, prompt, report = h.core.select_references(self.refs, raw, True)
        self.assertEqual([g['name'] for g in references['groups']], ['Eve', 'Room'])
        self.assertEqual(prompt, "summary:\n<Subject 1> dances in <Picture 2>. <d>[English] Hi.</d>\n")
        self.assertIn('Excluded: <Adam> (Adam)', report)
        self.assertIn('Included: <Room> (Room)', report)

    def test_numbered_tags_are_refused(self):
        for tag in ('<Picture 3>', '<Reference 1>'):
            with self.subTest(tag), self.assertRaisesRegex(ValueError, f'aliases only.*{tag}'):
                h.core.select_references(self.refs, f"summary:\n<Eve> dances in {tag}.\n", True)

    def test_no_alias_is_refused(self):
        with self.assertRaisesRegex(ValueError, 'no pack alias'):
            h.core.select_references(self.refs, "summary:\nA quiet room.\n", True)

    def test_filter_off_keeps_every_pack(self):
        raw = "summary:\n<Eve> dances in <Picture 3>.\n"
        references, prompt, _ = h.core.select_references(self.refs, raw, False)
        self.assertEqual(len(references['groups']), 3)
        self.assertIn('<Picture 3>', prompt)
