"""Check multimodal collation, candidate ownership, and reproducible window seeds."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from batch_generation import pack_prefixes, sample_prompt_batch, window_seed

try:
    import torch
except ImportError:
    torch = None


class SeedTests(unittest.TestCase):
    """Keep seed identity independent of process hash randomization and delimiters."""

    def test_ordered_identity(self):
        """Every changed scientific sampling input gets a different deterministic seed."""
        base = window_seed(42, 3, ['a', 'b'])
        self.assertEqual(base, window_seed(42, 3, ('a', 'b')))
        self.assertTrue(0 <= base < 2**63 - 1)
        alternatives = [window_seed(43, 3, ['a', 'b']), window_seed(42, 4, ['a', 'b']),
                        window_seed(42, 3, ['b', 'a']), window_seed(42, 3, ['a:b', 'c']),
                        window_seed(42, 3, ['a', 'b:c'])]
        self.assertEqual(len(set([base] + alternatives)), len(alternatives) + 1)

    def test_invalid_identity(self):
        """Ambiguous, empty, unordered, or fractional identities fail before generation."""
        for values in [(True, 1, ['a']), (2, -1, ['a']), (2, 1, []), (2, 1, {'a'}),
                       (2, 1, ['a', 'a']), (2, 1, ['']), (2, 1, [3])]:
            with self.subTest(values=values), self.assertRaises(ValueError):
                window_seed(*values)


@unittest.skipIf(torch is None, 'PyTorch is required for actual tensor checks')
class PackingTests(unittest.TestCase):
    """Preserve single-image content while enforcing the narrowly audited schema."""

    def prefix(self, ids, grid=(1, 2, 2), pixel_base=0., optional=True):
        """Build distinguishable test images with valid flattened patch counts."""
        token_ids = torch.tensor([ids], dtype=torch.int64)
        patches = grid[0] * grid[1] * grid[2]
        result = dict(input_ids=token_ids, attention_mask=torch.ones_like(token_ids),
                      image_grid_thw=torch.tensor([grid], dtype=torch.int64),
                      pixel_values=torch.arange(patches * 3, dtype=torch.float32).reshape(patches, 3) + pixel_base)
        if optional:
            result['mm_token_type_ids'] = torch.ones_like(token_ids)
        return result

    def test_left_padding_and_unchanged_image_order(self):
        """Unequal lengths receive only left padding; image patches remain in row order."""
        one = self.prefix([10, 11], pixel_base=100.)
        two = self.prefix([20, 21, 22, 23], grid=(1, 2, 4), pixel_base=200.)
        before = [{key: value.clone() for key, value in prefix.items()} for prefix in [one, two]]
        batch = pack_prefixes([one, two], 7)
        self.assertEqual(batch['input_ids'].tolist(), [[7, 7, 10, 11], [20, 21, 22, 23]])
        self.assertEqual(batch['attention_mask'].tolist(), [[0, 0, 1, 1], [1, 1, 1, 1]])
        self.assertEqual(batch['mm_token_type_ids'].tolist(), [[0, 0, 1, 1], [1, 1, 1, 1]])
        self.assertTrue(torch.equal(batch['pixel_values'][:4], one['pixel_values']))
        self.assertTrue(torch.equal(batch['pixel_values'][4:], two['pixel_values']))
        self.assertEqual(batch['image_grid_thw'].tolist(), [[1, 2, 2], [1, 2, 4]])
        for original, saved in zip([one, two], before):
            self.assertTrue(all(torch.equal(original[key], saved[key]) for key in original))
        batch['input_ids'][0, -1] = 999
        self.assertTrue(torch.equal(one['input_ids'], before[0]['input_ids']))

    def test_optional_field_absent_and_singleton(self):
        """A valid singleton without token types still receives owned batch storage."""
        original = self.prefix([10, 11], optional=False)
        batch = pack_prefixes([original], 0)
        self.assertNotIn('mm_token_type_ids', batch)
        self.assertTrue(all(torch.equal(original[key], batch[key]) for key in original))

    def test_invalid_prefixes(self):
        """Unknown fields, padding, videos, shape mismatch, and nonfinite pixels fail."""
        mutations = {
            'extra': lambda p: p.update(position_ids=torch.tensor([[0, 1]])),
            'missing': lambda p: p.pop('image_grid_thw'),
            'empty': lambda p: p.update(input_ids=torch.empty((1, 0), dtype=torch.int64)),
            'already_padded': lambda p: p.update(attention_mask=torch.tensor([[0, 1]])),
            'mask_wrong_shape': lambda p: p.update(attention_mask=torch.ones((1, 3), dtype=torch.int64)),
            'float_ids': lambda p: p.update(input_ids=p['input_ids'].float()),
            'negative_ids': lambda p: p.update(input_ids=torch.tensor([[-2, 3]])),
            'non_tensor': lambda p: p.update(pixel_values=[]),
            'two_images': lambda p: p.update(image_grid_thw=torch.tensor([[1, 2, 2], [1, 2, 2]])),
            'bad_grid': lambda p: p.update(image_grid_thw=torch.tensor([[0, 2, 2]])),
            'grid_dtype': lambda p: p.update(image_grid_thw=p['image_grid_thw'].float()),
            'patch_count': lambda p: p.update(pixel_values=p['pixel_values'][:3]),
            'patch_rank': lambda p: p.update(pixel_values=p['pixel_values'].reshape(1, 4, 3)),
            'patch_int': lambda p: p.update(pixel_values=p['pixel_values'].long()),
            'nonfinite': lambda p: p['pixel_values'].fill_(float('nan')),
            'bad_mm_shape': lambda p: p.update(mm_token_type_ids=torch.tensor([[0]])),
            'video_type': lambda p: p.update(mm_token_type_ids=torch.tensor([[0, 2]])),
        }
        for name, mutate in mutations.items():
            value = self.prefix([10, 11])
            mutate(value)
            with self.subTest(name=name), self.assertRaises(ValueError):
                pack_prefixes([value], 0)
        a, b = self.prefix([1, 2]), self.prefix([3, 4], optional=False)
        with self.assertRaises(ValueError):
            pack_prefixes([a, b], 0)
        for value in (None, [], [None]):
            with self.subTest(value=value), self.assertRaises(ValueError):
                pack_prefixes(value, 0)
        with self.assertRaises(ValueError):
            pack_prefixes([a], True)

    def test_dtype_and_patch_width_must_match(self):
        """Implicit dtype promotion and incompatible image patch widths are rejected."""
        a, b = self.prefix([1, 2]), self.prefix([3, 4])
        b['pixel_values'] = b['pixel_values'].double()
        with self.assertRaises(ValueError):
            pack_prefixes([a, b], 0)
        b = self.prefix([3, 4])
        b['pixel_values'] = torch.ones((4, 7))
        with self.assertRaises(ValueError):
            pack_prefixes([a, b], 0)


@unittest.skipIf(torch is None, 'PyTorch is required for actual tensor checks')
class SamplingTests(unittest.TestCase):
    """Exercise B×G expansion and EOS ownership using a deterministic fake model."""

    prefix = PackingTests.prefix

    def make_model(self, suffixes, eos=9, mutate=None):
        """Return a fake generator that enforces sampling configuration and source order."""
        outer = self

        class Model:
            """Only generation is faked; all collation and token extraction use torch."""
            generation_config = SimpleNamespace(bos_token_id=1, eos_token_id=eos)

            def eval(self):
                """Record that rollout generation uses evaluation mode."""
                self.evaluated = True
                return self

            def generate(self, **inputs):
                """Mimic Qwen's native repeat_interleave candidate ordering."""
                self.inputs = inputs
                config = inputs['generation_config']
                for name, value in dict(do_sample=True, temperature=1., top_p=1., top_k=0,
                                        use_cache=True, repetition_penalty=1.).items():
                    outer.assertEqual(getattr(config, name), value)
                self.returned = torch.cat((inputs['input_ids'].repeat_interleave(config.num_return_sequences, dim=0),
                                           torch.tensor(suffixes)), dim=1)
                if mutate:
                    self.returned = mutate(self.returned)
                return self.returned

        return Model()

    def run_sample(self, model, count=4, pad=9):
        """Run with a fake GenerationConfig so tests need no transformers installation."""
        seed_calls, resets = [], []
        tokenizer = SimpleNamespace(pad_token_id=pad, padding_side='right',
                                    decode=lambda ids, **kwargs: ','.join(str(x) for x in ids.tolist()))
        processor = SimpleNamespace(tokenizer=tokenizer)
        backend = SimpleNamespace(reset_rope=lambda value: resets.append(value))
        with patch.dict(sys.modules, {'transformers': SimpleNamespace(GenerationConfig=lambda **kwargs: SimpleNamespace(**kwargs))}):
            result = sample_prompt_batch(model, processor,
                [self.prefix([10, 11]), self.prefix([20, 21, 22])], 4, count, backend,
                1234, lambda module, seed: seed_calls.append((module, seed)))
        self.assertEqual(seed_calls, [(torch, 1234)])
        self.assertEqual(resets, [model])
        self.assertTrue(model.evaluated)
        self.assertEqual(tokenizer.padding_side, 'right')
        return result

    def test_two_images_four_candidates_eos_and_cpu_ownership(self):
        """First EOS is kept, padding is cut, and all eight responses retain image identity."""
        suffixes = [[101, 9, 9, 9], [102, 103, 9, 9], [104, 105, 106, 107], [9, 9, 9, 9],
                    [201, 9, 9, 9], [202, 203, 9, 9], [204, 205, 206, 207], [208, 209, 210, 9]]
        model = self.make_model(suffixes)
        result = self.run_sample(model)
        self.assertEqual([len(row) for row in result], [4, 4])
        self.assertEqual([value[0].tolist() for value in result[0]], [[101, 9], [102, 103, 9], [104, 105, 106, 107], [9]])
        self.assertEqual([value[0].tolist() for value in result[1]], [[201, 9], [202, 203, 9], [204, 205, 206, 207], [208, 209, 210, 9]])
        self.assertEqual([[value[2] for value in row] for row in result], [[True, True, False, True], [True, True, False, True]])
        self.assertTrue(all(value[0].device.type == 'cpu' for row in result for value in row))
        model.returned.fill_(0)
        self.assertEqual(result[1][0][0].tolist(), [201, 9])
        result[0][0][0][0] = 999
        self.assertEqual(result[0][1][0].tolist(), [102, 103, 9])

    def test_multiple_eos_and_pad_not_eos(self):
        """Only explicitly declared stop tokens terminate a completion."""
        suffixes = [[100 + i, 0, 8, 0] for i in range(8)]
        result = self.run_sample(self.make_model(suffixes, eos=[8, 9]), pad=0)
        self.assertEqual(result[0][0][0].tolist(), [100, 0, 8])
        self.assertTrue(result[0][0][2])

    def test_generation_shape_and_row_order_rejected(self):
        """A reordered, omitted, overlong, or empty candidate cannot silently change labels."""
        suffixes = [[100 + i, 9, 9, 9] for i in range(8)]
        mutations = [lambda values: values.flip(0), lambda values: values[:-1],
                     lambda values: values[:, :3], lambda values: torch.cat((values, values[:, -1:]), dim=1),
                     lambda values: values.float(), lambda values: {'sequences': values}]
        for mutate in mutations:
            with self.subTest(mutate=mutate), self.assertRaises(ValueError):
                self.run_sample(self.make_model(suffixes, mutate=mutate))


if __name__ == '__main__':
    unittest.main()
