import json
from pathlib import Path
import tempfile
import unittest

from specpilot.capture_control import start_capture
from specpilot.observer import RoundObserver


class CaptureControlTests(unittest.TestCase):
    def test_running_paused_capture_can_be_armed_exactly_once(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "run"
            with RoundObserver(root, {"source": "fixture", "config": {
                "start_paused": True, "run_id": "capture-test",
            }}):
                result = start_capture(root)
                marker = json.loads((root / "START.json").read_text())
                self.assertEqual(marker["run_id"], "capture-test")
                self.assertTrue(result["start_requested"])
                self.assertFalse(result["worker_acknowledged"])
                self.assertFalse(result["inference_sent"])
                with self.assertRaises(FileExistsError):
                    start_capture(root)
                self.assertEqual(json.loads((root / "START.json").read_text()), marker)
                self.assertEqual(list(root.glob(".start-*")), [])

    def test_closed_run_cannot_reopen(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "run"
            observer = RoundObserver(root, {"source": "fixture", "config": {
                "start_paused": True, "run_id": "capture-test",
            }})
            observer.close()
            with self.assertRaisesRegex(ValueError, "running"):
                start_capture(root)
            self.assertFalse((root / "START.json").exists())

    def test_unpaused_run_rejects_start_marker(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "run"
            with RoundObserver(root, {"source": "fixture", "config": {
                "start_paused": False, "run_id": "capture-test",
            }}):
                with self.assertRaisesRegex(ValueError, "start_paused"):
                    start_capture(root)
                self.assertFalse((root / "START.json").exists())


if __name__ == "__main__":
    unittest.main()
