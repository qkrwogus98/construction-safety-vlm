"""Image-mask reproducibility and input-contract tests, with no live model."""
from __future__ import annotations

import hashlib
import random
from pathlib import Path
import sys
import types
import unittest
from unittest import mock

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from papo_masking import mask_seed, masked_prompt_inputs, random_patch_blackening


def image_fixture(width=31, height=29):
    """Create a nonzero RGB image so blackened pixels can be identified exactly."""
    array = (np.arange(width * height * 3).reshape(height, width, 3) % 254 + 1).astype(np.uint8)
    return Image.fromarray(array)


class MaskTests(unittest.TestCase):
    """Check deterministic Bernoulli patches, complete edges, and no RNG pollution."""

    def test_exact_seeded_patch_selection_and_partial_edges(self):
        """Native 14-pixel patches include narrow right and bottom remainder patches."""
        original = image_fixture()
        masked, audit = random_patch_blackening(original, 14, .6, 17)
        expected_grid = np.random.RandomState(17).rand(3, 3) < .6
        pixel_mask = np.repeat(np.repeat(expected_grid, 14, axis=0), 14, axis=1)[:29, :31]
        expected = np.asarray(original).copy()
        expected[pixel_mask] = 0
        np.testing.assert_array_equal(np.asarray(masked), expected)
        self.assertEqual(audit['total_patches'], 9)
        self.assertEqual(audit['masked_patches'], int(expected_grid.sum()))
        self.assertEqual(audit['selection_sha256'], hashlib.sha256(expected_grid.tobytes()).hexdigest())
        self.assertEqual(audit['masked_image_sha256'], hashlib.sha256(expected.tobytes()).hexdigest())
        self.assertEqual(masked.size, original.size)
        self.assertEqual(masked.mode, 'RGB')

    def test_all_or_no_mask_preserves_size_and_original(self):
        """Probability endpoints exercise edge pixels without mutating the source image."""
        original = image_fixture()
        before = original.tobytes()
        unmasked, clear_audit = random_patch_blackening(original, 14, 0, 1)
        blackened, black_audit = random_patch_blackening(original, 14, 1, 1)
        self.assertEqual(unmasked.tobytes(), before)
        self.assertFalse(np.asarray(blackened).any())
        self.assertEqual(original.tobytes(), before)
        self.assertEqual(clear_audit['masked_patches'], 0)
        self.assertEqual(black_audit['masked_patches'], 9)
        self.assertIsNot(unmasked, original)

    def test_seed_namespace_and_replay(self):
        """Same sample/step replays exactly; sample and step changes use other seeds."""
        first_seed = mask_seed(20260917, 37, 'case-A')
        self.assertEqual(first_seed, mask_seed(20260917, 37, 'case-A'))
        seeds = {first_seed, mask_seed(20260917, 38, 'case-A'),
                 mask_seed(20260917, 37, 'case-B'), mask_seed(20260918, 37, 'case-A')}
        self.assertEqual(len(seeds), 4)
        image = image_fixture(280, 280)
        a, audit_a = random_patch_blackening(image, 14, .6, first_seed)
        b, audit_b = random_patch_blackening(image, 14, .6, first_seed)
        c, audit_c = random_patch_blackening(image, 14, .6, mask_seed(20260917, 38, 'case-A'))
        self.assertEqual(a.tobytes(), b.tobytes())
        self.assertEqual(audit_a, audit_b)
        self.assertNotEqual(audit_a['selection_sha256'], audit_c['selection_sha256'])

    def test_does_not_consume_rollout_rng(self):
        """Mask creation must not move NumPy, Python, or torch's sampling streams."""
        image = image_fixture()
        np_state, py_state, torch_state = np.random.get_state(), random.getstate(), torch.get_rng_state().clone()
        random_patch_blackening(image, 14, .6, mask_seed(7, 8, 'A'))
        actual_np = np.random.get_state()
        self.assertEqual(np_state[0], actual_np[0])
        np.testing.assert_array_equal(np_state[1], actual_np[1])
        self.assertEqual(np_state[2:], actual_np[2:])
        self.assertEqual(py_state, random.getstate())
        torch.testing.assert_close(torch_state, torch.get_rng_state(), rtol=0, atol=0)

    def test_invalid_mask_geometry_and_probabilities_fail(self):
        """Reject malformed preprocessing parameters instead of creating silent masks."""
        image = image_fixture()
        for patch in (0, -1, 1.2, True):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                random_patch_blackening(image, patch, .6, 1)
        for probability in (-.1, 1.1, float('nan'), float('inf')):
            with self.subTest(probability=probability), self.assertRaises(ValueError):
                random_patch_blackening(image, 14, probability, 1)
        with self.assertRaises(ValueError):
            random_patch_blackening(image.convert('L'), 14, .6, 1)


class ProcessorContractTests(unittest.TestCase):
    """Ensure only visual pixels change for paired likelihood evaluation."""

    def setUp(self):
        """Build fake processor/backend adapters that expose every input change."""
        self.image = image_fixture()
        self.row = {'id': 'A', 'image': self.image, 'prompt': 'inspect the image',
                    'truth_boxes': object(), 'focus_box': object()}
        self.config = {'mask_patch_size': 14, 'mask_ratio': .6}
        self.prefix = {'input_ids': torch.tensor([[1, 2, 3]]),
                       'attention_mask': torch.ones(1, 3, dtype=torch.long),
                       'image_grid_thw': torch.tensor([[1, 3, 3]]),
                       'pixel_values': torch.ones(29, 31, 3)}
        outer = self

        class Processor:
            """Represent a deterministic processor without loading model assets."""

            def apply_chat_template(self, prompt, **kwargs):
                """Return only the prompt; ground-truth fields are never accessed."""
                return prompt

            def __call__(self, text, images, **kwargs):
                """Preserve all structural tensors while encoding the masked pixels."""
                result = {key: value.clone() for key, value in outer.prefix.items()}
                result['pixel_values'] = torch.tensor(np.asarray(images[0]).copy(), dtype=torch.float32)
                return result

        self.processor = Processor()
        modules = {'common': types.SimpleNamespace(chat=lambda row, _: row['prompt']),
                   'modeling': types.SimpleNamespace(load_image=lambda row: row['image'])}
        self.module_patch = mock.patch.dict(sys.modules, modules)
        self.module_patch.start()
        self.addCleanup(self.module_patch.stop)

    def test_only_pixels_change_and_labels_are_unused(self):
        """Paired forward inputs must retain original text, masks, and visual grid."""
        result, audit = masked_prompt_inputs(self.processor, self.row, self.prefix, self.config, 7, 9)
        for key in self.prefix:
            if key != 'pixel_values':
                torch.testing.assert_close(result[key], self.prefix[key], rtol=0, atol=0)
        self.assertFalse(torch.equal(result['pixel_values'], self.prefix['pixel_values']))
        self.assertEqual(audit['seed'], mask_seed(7, 9, 'A'))

    def test_text_or_grid_mismatch_fails_closed(self):
        """A shape or token mismatch cannot silently become a perception score."""
        for field in ('input_ids', 'image_grid_thw', 'attention_mask'):
            with self.subTest(field=field):
                prefix = {key: value.clone() for key, value in self.prefix.items()}
                prefix[field].view(-1)[0] += 1
                with self.assertRaisesRegex(ValueError, 'nonpixel'):
                    masked_prompt_inputs(self.processor, self.row, prefix, self.config, 7, 9)
        prefix = dict(self.prefix, pixel_values=torch.ones(1))
        with self.assertRaisesRegex(ValueError, 'shape'):
            masked_prompt_inputs(self.processor, self.row, prefix, self.config, 7, 9)


if __name__ == '__main__':
    unittest.main(verbosity=2)
