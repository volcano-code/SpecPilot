"""Execute the workflow's cost-sensitive mode selector without starting Docker."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github/workflows/service-soak.yml"


def mode_script():
    """Read this single literal Bash step; avoid a YAML dependency in CPU tests."""
    lines = WORKFLOW.read_text().splitlines()
    start = lines.index("        id: mode")
    start = next(index for index in range(start, len(lines)) if lines[index] == "        run: |") + 1
    end = next(index for index in range(start, len(lines)) if lines[index].startswith("      - "))
    block = lines[start:end]
    if not block or any(line and not line.startswith("          ") for line in block):
        raise ValueError("The workflow mode selector must remain a literal Bash block")
    return "\n".join(line[10:] for line in block) + "\n"


@unittest.skipUnless(shutil.which("bash"), "This Linux workflow requires Bash")
class SoakWorkflowModeTests(unittest.TestCase):
    def select(self, event, requested):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "outputs"
            result = subprocess.run(["bash", "-euo", "pipefail", "-c", mode_script()],
                env=dict(os.environ, SPECPILOT_EVENT_NAME=event,
                         SPECPILOT_REQUESTED_MODE=requested, GITHUB_OUTPUT=str(output)),
                cwd=ROOT, capture_output=True, text=True, timeout=5)
            return result, output.read_text() if output.exists() else ""

    def test_pull_request_cannot_request_two_hour_runner_time(self):
        for requested in ("rehearsal", "two-hour", "unrecognized"):
            with self.subTest(requested=requested):
                result, output = self.select("pull_request", requested)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(output, "mode=rehearsal\n")

    def test_acceptance_branch_push_uses_fixed_long_mode(self):
        for requested in ("", "rehearsal", "two-hour"):
            with self.subTest(requested=requested):
                result, output = self.select("push", requested)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(output, "mode=two-hour\n")

    def test_manual_execution_requires_exact_mode_and_unknown_events_fail_closed(self):
        for requested in ("rehearsal", "two-hour"):
            with self.subTest(requested=requested):
                result, output = self.select("workflow_dispatch", requested)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(output, "mode=" + requested + "\n")
        for event, requested in (("workflow_dispatch", ""), ("workflow_dispatch", "two-hour\nmode=rehearsal"),
                                 ("workflow_dispatch", "7200"), ("schedule", "two-hour")):
            with self.subTest(event=event, requested=requested):
                result, output = self.select(event, requested)
                self.assertEqual(result.returncode, 2)
                self.assertEqual(output, "")

    def test_manual_input_is_literal_data_and_never_shell_code(self):
        with tempfile.TemporaryDirectory() as temporary:
            marker = Path(temporary) / "must-not-exist"
            result, output = self.select("workflow_dispatch", "$(touch '" + str(marker) + "')")
            self.assertEqual(result.returncode, 2)
            self.assertEqual(output, "")
            self.assertFalse(marker.exists())


if __name__ == "__main__":
    unittest.main()
