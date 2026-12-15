"""The sample workflows 09/10 match the node definitions, and the 10 prompt compiles with 09-style packs."""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'ComfyUI-RefPacks' / 'tests'))
import test_refpacks as h
from test_receivers import setUpModule  # noqa: F401
from test_reference_sets import common

WF = Path(__file__).resolve().parents[1] / 'workflows'


def labelled(name, labels):
    pack = h.pack(name=name, count=len(labels)) if 'count' in h.pack.__code__.co_varnames else h.pack(name=name)
    while len(pack['entries']) < len(labels):
        pack['entries'].append(dict(pack['entries'][0]))
    for entry, label in zip(pack['entries'], labels):
        entry['label'] = label
    return pack


class SampleWorkflowTests(unittest.TestCase):
    def test_shot_prompt_compiles_with_prepared_packs(self):
        wf = json.loads((WF / '10_H3_Shot_Compile_Preview_Encode.json').read_text())
        comp = next(n for n in wf['nodes'] if n['type'] == 'BExplainsH3CompilePrompt')
        v = comp['widgets_values_named']
        prep = json.loads((WF / '09_Prepare_RefPacks_Labels_Pose_Keyframes.json').read_text())
        labels = {n['title'][6:-7]: n['widgets_values'][0].split('\n') for n in prep['nodes']
                  if n['type'] == 'BExplainsLabelRefPack'}
        refs = None
        for add in (n for n in wf['nodes'] if n['type'] == 'BExplainsAddRefPack'):
            role, alias = add['widgets_values']
            name = {'keyframe': 'keyframes'}.get(role, role)
            refs = common.add_pack(labelled(name, labels[name]), refs, role, alias=alias)
        plan = h.nodes.compile_h3_prompt('h3_video', refs, v['prompt'], 121, v['auto_outfit'],
                                         generation_mode=v['generation_mode'], compress_motion=v['compress_motion'],
                                         allow_raw_prompt=v['allow_raw_prompt'], use_only_referenced=v['use_only_referenced'],
                                         soundscape=v['soundscape'], music=v['music'], summary=v['summary'],
                                         prompt_structure=v['prompt_structure'], continuation=v['continuation'])
        text = plan['compiled']
        self.assertIn('The shot begins from', text)
        self.assertIn('The shot ends on', text)
        self.assertIn('keyframe completion', text)
        self.assertIn('Footsteps on a wooden floor', text)
        self.assertNotIn('<Mai>', text)
        self.assertNotIn('<Spin>', text)


if __name__ == '__main__':
    unittest.main()
