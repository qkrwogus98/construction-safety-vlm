"""Verify the canonical runner's real identity boundary with tiny local assets.

These records and adapter bytes are deliberately synthetic: they exercise file
integrity and identity construction, not model loading or a valid training run.
Only absent PEFT version metadata is supplied; no installed version is hidden.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from construction_safety_vlm._support import runner


class RunnerIdentityTests(unittest.TestCase):
    """Exercise real hashes and validation, without opening a model or GPU."""

    def setUp(self):
        """Build independent tiny assets satisfying only build_identity's contract."""
        temporary = tempfile.TemporaryDirectory(prefix='canonical-identity-')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = Path(runner.__file__).resolve().parents[1]
        dataset = self.root / 'dataset'
        dataset.mkdir()
        self.rows = {
            'train': [{'id': 'synthetic-train-1'}, {'id': 'synthetic-train-2'}],
            'validation': [{'id': 'synthetic-validation-1'}],
            'test': [{'id': 'synthetic-test-1'}],
        }
        for split, rows in self.rows.items():
            (dataset / f'{split}.jsonl').write_text(
                ''.join(json.dumps(row) + '\n' for row in rows))
        self.write_json(dataset / 'contract.json', {'purpose': 'synthetic identity fixture'})
        self.manifest = {
            'export_sha256': {split: self.digest(dataset / f'{split}.jsonl')
                              for split in self.rows},
            'contract_sha256': self.digest(dataset / 'contract.json'),
            'counts': {split: len(rows) for split, rows in self.rows.items()},
        }
        self.write_json(dataset / 'manifest.json', self.manifest)
        original = self.root / 'original-sft'
        policy = self.root / 'policy-copy'
        reference = self.root / 'reference-copy'
        original.mkdir()
        self.write_json(original / 'adapter_config.json', {'purpose': 'synthetic fixture'})
        (original / 'adapter_model.safetensors').write_bytes(b'not a real model: identity fixture')
        shutil.copytree(original, policy)
        shutil.copytree(original, reference)
        self.write_json(self.root / 'clone_manifest.json', {
            'source': str(original),
            'source_sha256': {name: self.digest(original / name)
                              for name in ('adapter_config.json', 'adapter_model.safetensors')},
        })
        self.write_json(self.root / 'sft_report.json', {'success': True, 'optimizer_steps': 3294})
        self.write_json(self.root / 'sft_config.json', {'purpose': 'synthetic fixture'})
        # Full training config validation still requires the historical population
        # size. This small fixture targets build_identity, not validate_config.
        self.config = {
            'implementation': 'canonical-care-v1',
            'dataset_dir': str(dataset),
            'adapter_path': str(policy),
            'reference_adapter_path': str(reference),
            'clone_manifest': str(self.root / 'clone_manifest.json'),
            'sft_training_report': str(self.root / 'sft_report.json'),
            'sft_config': str(self.root / 'sft_config.json'),
            'train_expected_samples': 2,
            'validation_expected_samples': 1,
            'train_steps': 1,
            'prompts_per_step': 2,
        }
        installed_version = importlib.metadata.version

        def version_with_optional_peft(name):
            """Use actual local metadata; supply a visible fixture only if PEFT is absent."""
            try:
                return installed_version(name)
            except importlib.metadata.PackageNotFoundError:
                if name == 'peft':
                    return 'not-installed-synthetic-test-metadata'
                raise

        metadata_patch = patch.object(importlib.metadata, 'version', side_effect=version_with_optional_peft)
        metadata_patch.start()
        self.addCleanup(metadata_patch.stop)

    @staticmethod
    def digest(path):
        """Compute the independent expected file digest without runner helpers."""
        return hashlib.sha256(path.read_bytes()).hexdigest()

    @staticmethod
    def write_json(path, value):
        """Write a tiny fixture predictably; these files never leave the temporary directory."""
        path.write_text(json.dumps(value, sort_keys=True) + '\n')

    def test_identity_binds_marker_algorithms_helpers_and_ontology(self):
        """Changes to support code must invalidate the same boundary as core algorithms."""
        identity, train, validation = runner.build_identity(self.config)
        self.assertEqual(identity['implementation'], 'canonical-care-v1')
        self.assertEqual(identity['config_without_arm_and_profile_path']['implementation'],
                         'canonical-care-v1')
        self.assertEqual(train, self.rows['train'])
        self.assertEqual(validation, self.rows['validation'])
        expected_files = (
            'data.py', 'rewards.py', 'credit_assignment.py', 'assessment_loss.py',
            'trainer.py', 'evaluation.py', '_support/runner.py',
            '_support/model_backend.py', '_support/objective.py',
            '_support/recovery.py', '_support/object_ontology_v2.json',
        )
        for name in expected_files:
            with self.subTest(source=name):
                self.assertEqual(identity['code'][name], self.digest(self.source / name))
        self.assertTrue(all(not Path(name).is_absolute() for name in identity['code']))

    def test_support_source_change_invalidates_identity_after_relocation(self):
        """Relocation alone preserves identity, but editing a copied helper changes it."""
        original, _, _ = runner.build_identity(self.config)
        copied = self.root / 'relocated-package'
        shutil.copytree(self.source, copied, ignore=shutil.ignore_patterns('__pycache__'))
        # Redirect only source discovery, leaving the actual canonical function in
        # use. Never modify the real package just to probe invalidation behavior.
        with patch.object(runner, '__file__', str(copied / '_support/runner.py')):
            relocated, _, _ = runner.build_identity(self.config)
            self.assertEqual(relocated, original)
            helper = copied / '_support/objective.py'
            helper.write_text(helper.read_text() + '\n# Synthetic identity-change probe.\n')
            changed, _, _ = runner.build_identity(self.config)
        changed_keys = {name for name in original['code']
                        if original['code'][name] != changed['code'][name]}
        self.assertEqual(changed_keys, {'_support/objective.py'})
        self.assertNotEqual(runner.canonical_hash(original), runner.canonical_hash(changed))
        self.assertEqual(self.digest(self.source / '_support/objective.py'),
                         original['code']['_support/objective.py'])

    def test_identity_rejects_dataset_content_that_disagrees_with_manifest(self):
        """A split changed after export must fail before model/runtime loading."""
        dataset = Path(self.config['dataset_dir'])
        with (dataset / 'train.jsonl').open('a') as stream:
            stream.write(json.dumps({'id': 'synthetic-added-after-export'}) + '\n')
        with self.assertRaisesRegex(ValueError, 'Changed dataset split: train'):
            runner.build_identity(self.config)

    def test_identity_rejects_incorrect_manifest_population(self):
        """A valid split hash cannot hide an incorrect full-validation denominator."""
        self.manifest['counts']['validation'] = 2
        self.write_json(Path(self.config['dataset_dir']) / 'manifest.json', self.manifest)
        with self.assertRaisesRegex(ValueError, 'Validation must cover the entire manifest population'):
            runner.build_identity(self.config)
