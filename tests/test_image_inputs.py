from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'ComfyUI-RefPacks' / 'tests'))
import test_refpacks as h
import torch


class ImageInputsTests(unittest.TestCase):
    def test_mixed_shapes_batches_order_and_legacy_calls(self):
        images = torch.full((2, 32, 64, 3), 0.1)
        portrait = torch.full((1, 64, 32, 3), 0.2)
        square = torch.full((1, 32, 32, 3), 0.3)
        node = h.nodes.BExplainsH3EncodeImages()
        for kind in ('MiniMaxH3ImageVAE', 'PH3ImageVAE', 'MiniMaxH3VideoVAE'):
            calls = []
            def encode(pixels):
                calls.append(pixels.clone())
                return torch.zeros(1, 24, 1, pixels.shape[1]//16, pixels.shape[2]//16)
            vae = types.SimpleNamespace(first_stage_model=type(kind, (), {})(), encode=encode)
            # Isolate normal native resizing from input collection: verify the
            # native helpers receive every source at its own shape and framing.
            with patch.object(h.nodes, '_resize_area', side_effect=lambda image,*args,**kwargs:image), patch.object(h.native, '_size_short_edge', side_effect=lambda w,h,*args:(w,h)):
                result = node.encode(vae, images, 'mixed', image_10=square, image_2=portrait)[0]
                self.assertEqual([tuple(x.shape) for x in calls], [(1,32,64,3)]*2+[(1,64,32,3),(1,32,32,3)])
                self.assertEqual(len(result['entries']), 4)
                for actual, expected in zip(calls, [images[:1],images[1:],portrait,square]):
                    self.assertTrue(torch.equal(actual, expected))
                legacy = node.encode(vae, images, 'legacy')[0]
                self.assertEqual(len(legacy['entries']), 2)

    def test_schema_keeps_existing_input_and_widget_order(self):
        schema = h.nodes.BExplainsH3EncodeImages.INPUT_TYPES()
        self.assertEqual(list(schema['required']), ['vae','name','reference_megapixels'])
        self.assertEqual(list(schema['optional'])[:2], ['images','image_2'])
        self.assertEqual(schema['optional']['image_2'][0], 'IMAGE')
        self.assertEqual(len(schema['optional']), 64)

    def test_disconnected_media_inputs_skip_all_h3_encoders(self):
        image=h.nodes.BExplainsH3EncodeImages()
        video=h.nodes.BExplainsH3EncodeVideo()
        audio=h.nodes.BExplainsH3EncodeAudio()
        self.assertIn('frames',video.INPUT_TYPES()['optional'])
        self.assertIn('audio',audio.INPUT_TYPES()['optional'])
        unusable_vae=object()
        self.assertEqual(image.encode(unusable_vae),(None,))
        self.assertEqual(video.encode(unusable_vae),(None,))
        self.assertEqual(audio.encode(unusable_vae),(None,))
        self.assertEqual(h.shared_package.nodes.BExplainsAddRefPack().add(image.encode(unusable_vae)[0],'reference')[0]['groups'],[])

    def test_later_image_input_encodes_without_first_input(self):
        node=h.nodes.BExplainsH3EncodeImages()
        calls=[]
        def encode(pixels):
            calls.append(pixels.clone())
            return torch.zeros(1,24,1,pixels.shape[1]//16,pixels.shape[2]//16)
        vae=types.SimpleNamespace(first_stage_model=type('MiniMaxH3VideoVAE',(),{})(),encode=encode)
        with patch.object(h.nodes,'_resize_area',side_effect=lambda image,*args,**kwargs:image):
            pack=node.encode(vae,image_2=torch.ones(1,32,32,3))[0]
        self.assertEqual(len(calls),1)
        self.assertEqual(len(pack['entries']),1)
