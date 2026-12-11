"""Public installation commands fail safely before any engine download."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'configs/phase1_compatibility_manifest.json'
LOCK = ROOT / 'environment/phase1/python312/requirements.lock'
RESOLUTION = ROOT / 'environment/phase1/python312/resolution.json'


class Phase1InstallCLITests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def invoke(self, *args):
        return subprocess.run([sys.executable, '-m', 'specpilot', 'phase1', *map(str, args)],
                              cwd=ROOT, text=True, capture_output=True, timeout=20, check=False)

    def install(self, output, *args):
        return self.invoke('install', '--manifest', MANIFEST, '--lock', LOCK,
                           '--resolution', RESOLUTION, '--output', output,
                           '--min-start-free-gib', '0', '--min-free-gib', '0', *args)

    def test_missing_installer_retains_blocked_evidence_without_network(self):
        destination = self.root / 'installation'
        result = self.install(destination, '--uv', self.root / 'absent-uv')
        self.assertEqual(result.returncode, 1, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report, json.loads((destination / 'install.json').read_text()))
        self.assertIn('uv_not_available', {item['code'] for item in report['blockers']})
        self.assertFalse(report['packages_installed'])
        self.assertFalse(report['gpu_execution_verified'])
        self.assertFalse((destination / 'env').exists())

    def test_existing_output_is_preserved(self):
        destination = self.root / 'existing'
        destination.mkdir()
        marker = destination / 'user-data'
        marker.write_text('keep this')
        result = self.install(destination, '--uv', self.root / 'absent-uv')
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(list(destination.iterdir()), [marker])
        self.assertEqual(marker.read_text(), 'keep this')

    def test_nonfinite_budgets_are_input_errors_without_output(self):
        for name, value in (('--min-start-free-gib', 'nan'), ('--max-storage-gib', 'inf'),
                            ('--min-free-gib', '-1')):
            with self.subTest(name=name, value=value):
                destination = self.root / name.removeprefix('--')
                result = self.install(destination, name, value)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertNotIn('Traceback', result.stderr)
                self.assertFalse(destination.exists())

    def audit(self, inventory, output):
        return self.invoke('audit-install', '--manifest', MANIFEST, '--lock', LOCK,
                           '--engine-inventory', inventory, '--output', output)

    def test_audit_output_cannot_replace_input_or_a_hardlink(self):
        inventory = self.root / 'inventory.json'
        inventory.write_text('{"fixture": true}')
        alias = self.root / 'alias.json'
        os.link(inventory, alias)
        for output in (inventory, alias, LOCK, MANIFEST):
            with self.subTest(output=output):
                result = self.audit(inventory, output)
                self.assertEqual(result.returncode, 2)
                self.assertIn('must not overwrite', result.stderr)
        self.assertEqual(inventory.read_text(), '{"fixture": true}')

    def test_audit_cannot_write_inside_its_interpreter(self):
        inventory = self.root / 'inventory.json'
        inventory.write_text('{}')
        output = Path(sys.prefix) / 'specpilot-forbidden-audit.json'
        self.assertFalse(output.exists())
        result = self.audit(inventory, output)
        self.assertEqual(result.returncode, 2)
        self.assertIn('outside the audited interpreter prefix', result.stderr)
        self.assertFalse(output.exists())

    def test_missing_native_interpreter_is_a_failed_retained_gate(self):
        destination = self.root / 'native'
        result = self.invoke('native-probe', '--python', self.root / 'missing-python',
                             '--output', destination)
        self.assertEqual(result.returncode, 1, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report, json.loads((destination / 'native.json').read_text()))
        self.assertEqual(report['status'], 'blocked')
        self.assertFalse(report['passed'])
        self.assertFalse(report['deployment_ready'])
        self.assertEqual(report['probes'], [])


if __name__ == '__main__':
    unittest.main()
