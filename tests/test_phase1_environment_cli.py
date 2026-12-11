"""Public CLI checks for lock preparation and read-only byte verification."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'configs/phase1_compatibility_manifest.json'
PROFILE = json.loads(MANIFEST.read_text())


class Phase1EnvironmentCLITests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / 'engine'
        self.source.mkdir()
        self.content = b'VALUE = 1\n'
        (self.source / 'example.py').write_bytes(self.content)
        self.inventory = self.root / 'inventory.json'
        self.document = {
            'schema_version': 1, 'kind': 'engine', 'repo': PROFILE['engine']['repo'],
            'revision': PROFILE['engine']['revision'], 'origin': 'engine_github_git_tree',
            'scope': 'python_source_files', 'source_prefix': 'python/sglang/', 'complete': True,
            'files': [{'path': 'example.py', 'size': len(self.content), 'digest': {
                'algorithm': 'git_blob_sha1',
                'value': hashlib.sha1(b'blob ' + str(len(self.content)).encode() + b'\0' + self.content).hexdigest(),
            }}],
        }
        self.inventory.write_text(json.dumps(self.document))

    def invoke(self, command, *args):
        return subprocess.run([sys.executable, '-m', 'specpilot', 'phase1', command,
                               '--manifest', str(MANIFEST), *args], cwd=ROOT,
                              text=True, capture_output=True, timeout=15, check=False)

    def verify(self, *args):
        return self.invoke('verify', '--kind', 'engine', '--inventory', str(self.inventory),
                           '--root', str(self.source), *args)

    def test_matching_bytes_do_not_become_independent_source_or_gpu_attestation(self):
        output = self.root / 'report.json'
        completed = self.verify('--output', str(output))
        self.assertEqual(completed.returncode, 0, completed.stderr)
        report = json.loads(completed.stdout)
        self.assertTrue(report['source_scope_verified'])
        self.assertFalse(report['source_independently_attested'])
        self.assertFalse(report['model_execution_verified'])
        self.assertFalse(report['gpu_execution_verified'])
        self.assertEqual(report, json.loads(output.read_text()))

    def test_same_size_corruption_is_a_failed_check(self):
        (self.source / 'example.py').write_bytes(b'VALUE = 2\n')
        completed = self.verify()
        self.assertEqual(completed.returncode, 1, completed.stderr)
        report = json.loads(completed.stdout)
        self.assertFalse(report['ready'])
        self.assertIn('digest_mismatch', {item['code'] for item in report['blockers']})

    def test_unlisted_source_file_is_not_silently_ignored(self):
        (self.source / 'injected.py').write_text('unexpected')
        completed = self.verify()
        self.assertEqual(completed.returncode, 1, completed.stderr)
        self.assertEqual(json.loads(completed.stdout)['unexpected_paths'], ['injected.py'])

    def test_inventory_cannot_claim_a_different_revision(self):
        self.document['revision'] = 'a' * 40
        self.inventory.write_text(json.dumps(self.document))
        completed = self.verify()
        self.assertEqual(completed.returncode, 2)
        self.assertIn('differs', completed.stderr)

    def test_output_cannot_overwrite_input_or_verified_files(self):
        original = self.inventory.read_bytes()
        for destination in (self.inventory, self.source / 'report.json', self.source / 'example.py'):
            with self.subTest(destination=destination):
                completed = self.verify('--output', str(destination))
                self.assertEqual(completed.returncode, 2)
        self.assertEqual(self.inventory.read_bytes(), original)
        self.assertEqual((self.source / 'example.py').read_bytes(), self.content)
        self.assertFalse((self.source / 'report.json').exists())

    def test_missing_resolver_retains_blocked_report_without_network(self):
        output = self.root / 'resolution'
        completed = self.invoke('resolve', '--uv', str(self.root / 'no-uv'), '--output', str(output))
        self.assertEqual(completed.returncode, 1, completed.stderr)
        report = json.loads(completed.stdout)
        self.assertEqual(report['status'], 'blocked')
        self.assertFalse(report['resolution_verified'])
        self.assertFalse(report['packages_installed'])
        self.assertEqual(report, json.loads((output / 'resolution.json').read_text()))

    def test_bad_saved_lock_is_blocked_without_importing_packages(self):
        lock = self.root / 'requirements.lock'
        lock.write_text('sglang==0.5.23\n')
        evidence = self.root / 'resolution.json'
        evidence.write_text('{}')
        completed = self.invoke('check-lock', '--lock', str(lock), '--resolution', str(evidence))
        self.assertEqual(completed.returncode, 1, completed.stderr)
        report = json.loads(completed.stdout)
        self.assertFalse(report['lock_consistency_verified'])
        self.assertFalse(report['installed_environment_verified'])


if __name__ == '__main__':
    unittest.main()
