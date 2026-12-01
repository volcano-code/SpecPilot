"""Explicitly arm a new capture after server warmup, without sending inference."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile

from .rounds import strict_json_loads


def start_capture(run_dir: str | Path) -> dict:
    root = Path(run_dir).expanduser().resolve()
    manifest = strict_json_loads((root / "observer.json").read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("status") != "running":
        raise ValueError("Only a running observer can be armed")
    provenance = manifest.get("provenance")
    if not isinstance(provenance, dict) or not isinstance(provenance.get("config"), dict):
        raise ValueError("Capture manifest lacks a valid bridge config")
    config = provenance["config"]
    if config.get("start_paused") is not True:
        raise ValueError("This run did not request start_paused=true")
    run_id = config.get("run_id")
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("Capture manifest is missing its run_id")
    target = root / "START.json"
    value = {"schema_version": 1, "run_id": run_id,
             "requested_at_utc": datetime.now(timezone.utc).isoformat()}
    # Publish a fully written marker atomically and exclusively. A worker must
    # never observe the empty/partial file between open("x") and close().
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=root,
                                         prefix=".start-", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(json.dumps(value, allow_nan=False, sort_keys=True) + "\n")
        os.link(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return {"schema_version": 1, "run_id": run_id, "marker_path": str(target),
            "start_requested": True, "worker_acknowledged": False,
            "boundary": "next_decode_forward", "inference_sent": False,
            "note": "The worker records capture_started when it next reaches a decode boundary; this command only requests arming."}
