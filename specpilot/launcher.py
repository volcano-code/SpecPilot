"""Foreground engine execution with immutable launch intent and bounded shutdown."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
from typing import Callable

from . import __version__
from .bridge_config import load_bridge_config
from .integrations.sglang import build_launch_command, load_engine_config
from .io import read_json, write_json


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


BRIDGE_ENV = "SPECPILOT_BRIDGE_CONFIG"


def prepare_bridge_config(engine_config: dict, mode: str, path: str | None) -> dict | None:
    """Validate launch intent before source modification, GPU work or downloads."""
    if path is None:
        return None
    if mode != "adaptive" or engine_config["disable_overlap_schedule"] is not True:
        raise ValueError("A bridge requires --mode adaptive and disable_overlap_schedule=true")
    config = load_bridge_config(path)
    if config["mode"] in {"table", "ridge"}:
        from .modeling import load_predictor
        predictor = load_predictor(config["model_path"])
        if predictor.metadata["kind"] != config["mode"]:
            raise ValueError("Bridge mode does not match the model artifact kind")
        if predictor.contains_fixture_data and not config["allow_fixture_model"]:
            raise ValueError("Fixture-trained model requires explicit allow_fixture_model=true")
        from .binding import validate_launch_compatibility
        validate_launch_compatibility(predictor.metadata, engine_config, config)
    return config


def _stop_owned_process(process: subprocess.Popen) -> dict:
    """Ask the owned parent to drain workers before using a bounded group kill.

    SGLang v0.5.22's tokenizer SIGTERM handler dispatches ShutdownReq to its
    scheduler. Sending the initial SIGTERM to the entire group bypasses that
    graceful path and can strand a capture manifest in the running state.
    """
    if process.poll() is not None:
        return {"method": "already_exited", "graceful_requested": False}
    process.terminate()
    try:
        process.wait(timeout=40)
        return {"method": "parent_sigterm", "graceful_requested": True, "forced_group_kill": False}
    except subprocess.TimeoutExpired:
        if os.name == "posix":
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()
        process.wait(timeout=10)
        return {"method": "timeout_group_kill", "graceful_requested": True, "forced_group_kill": True}


def launch_engine(config_path: str, mode: str, output_dir: str, *, step: int | None = None,
                  bridge_config_path: str | None = None,
                  supervisor: Callable[[subprocess.Popen], None] | None = None) -> int:
    """Execute only a locally installed, reference-compatible SGLang release.

    This is an explicit model-serving operation. It can download checkpoints
    and occupy a GPU until interrupted. It is never invoked by diagnosis.
    Configuration and API inspection record intent; only an HTTP smoke plus
    actual requests establish successful model execution. An optional supervisor
    runs against the actual owned engine process while its logs continue to
    drain. Returning from that callback requests graceful shutdown; callback
    errors are retained after cleanup and never converted into successful runs.
    """
    config = load_engine_config(config_path)
    if supervisor is not None and not callable(supervisor):
        raise TypeError("supervisor must be callable")
    command = build_launch_command(config_path, mode, step=step)
    bridge_config = prepare_bridge_config(config, mode, bridge_config_path)
    # A prior shell experiment must not silently turn a baseline into a custom
    # policy run. Only the explicit launcher argument can enable this bridge.
    child_env = dict(os.environ)
    child_env.pop(BRIDGE_ENV, None)
    # Inspect the same interpreter that starts the engine. This avoids certifying
    # the CLI environment and accidentally executing a different Python's SGLang.
    probe_code = (
        "import json; from specpilot.integrations.sglang import probe_installed_api; "
        "print(json.dumps(probe_installed_api(), allow_nan=False))"
    )
    try:
        probe = subprocess.run([config["python_executable"], "-c", probe_code],
                               capture_output=True, text=True, timeout=20, check=False, env=child_env)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("Engine interpreter API inspection timed out after 20 seconds") from exc
    if probe.returncode != 0:
        raise RuntimeError("Engine interpreter could not inspect SpecPilot/SGLang. Install SpecPilot in that interpreter or run from the source root.")
    from .rounds import strict_json_loads
    try:
        api = strict_json_loads(probe.stdout.strip())
    except ValueError as exc:
        raise RuntimeError("Engine interpreter returned invalid API probe output") from exc
    required = ("installed", "version_matches_reference", "launch_graph_fields_match")
    if (not isinstance(api, dict) or not all(api.get(key) is True for key in required)
            or api.get("version") != config["sglang_version"]
            or api.get("reference_version") != config["sglang_version"]):
        raise RuntimeError("Installed SGLang does not match this release's version/graph API. Run engine probe in the engine interpreter; see docs/sglang_integration.md.")
    if mode == "adaptive" and api.get("adaptive_protocol_matches") is not True:
        raise RuntimeError("Native adaptive policy protocol does not match the reference release")
    if bridge_config is not None and (not isinstance(api.get("bridge_source_patch"), dict)
                                     or api["bridge_source_patch"].get("state") != "applied"):
        raise RuntimeError("Bridge launch requires the exact source patch in the engine interpreter; run engine patch inspect/apply first")

    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    if any(target.iterdir()):
        raise ValueError("Launch output directory must be empty to preserve prior evidence")
    if bridge_config is not None:
        capture = Path(bridge_config["output_dir"])
        if capture == target.resolve() or capture in target.resolve().parents:
            raise ValueError("Capture output must be separate from, or inside, the launch directory")
        if capture.exists() and (not capture.is_dir() or any(capture.iterdir())):
            raise ValueError("Capture output directory must be empty")
    adaptive = read_json(config["adaptive_config"])
    write_json(target / "engine_config.json", config)
    write_json(target / "adaptive_config.json", adaptive)
    if mode == "adaptive":
        position = command.index("--speculative-adaptive-config") + 1
        command[position] = str((target / "adaptive_config.json").resolve())
    policy_hash = None
    model_binding = None
    if bridge_config is not None:
        if bridge_config["model_path"] is not None:
            policy_bytes = Path(bridge_config["model_path"]).read_bytes()
            policy_hash = hashlib.sha256(policy_bytes).hexdigest()
            (target / "policy_model.json").write_bytes(policy_bytes)
            bridge_config["model_path"] = str((target / "policy_model.json").resolve())
            # Revalidate the exact immutable copy that the worker will load;
            # the source model may have changed since launch-intent checking.
            from .binding import validate_launch_compatibility
            from .modeling import load_predictor
            copied_predictor = load_predictor(bridge_config["model_path"])
            if copied_predictor.metadata["kind"] != bridge_config["mode"]:
                raise ValueError("Copied cost model kind differs from bridge mode")
            model_binding = validate_launch_compatibility(copied_predictor.metadata, config, bridge_config)
        write_json(target / "bridge_config.json", bridge_config)
        child_env[BRIDGE_ENV] = str((target / "bridge_config.json").resolve())
    manifest = {
        "schema_version": 1, "specpilot_version": __version__, "mode": mode,
        "static_step": step if mode == "static" else None, "argv": command,
        "config_source_sha256": hashlib.sha256(Path(config_path).read_bytes()).hexdigest(),
        "adaptive_source_sha256": hashlib.sha256(Path(config["adaptive_config"]).read_bytes()).hexdigest(),
        "api_probe": api, "started_at_utc": _now(), "finished_at_utc": None,
        "exit_code": None, "interrupted": False,
        "bridge_mode": bridge_config["mode"] if bridge_config else None,
        "bridge_config": bridge_config, "policy_model_sha256": policy_hash,
        "policy_environment_binding": model_binding,
        "bridge_source_sha256": (hashlib.sha256(Path(bridge_config_path).read_bytes()).hexdigest()
                                 if bridge_config_path is not None else None),
        "inherited_bridge_environment_cleared": True, "shutdown": None,
        "supervisor_requested": supervisor is not None, "supervisor_completed": False,
        "engine_pid": None, "engine_exit_code": None, "cleanup_errors": [],
        "gpu_execution_verified": False,
        "note": "A process launch is not proof of model execution. Capture engine smoke and request artifacts separately.",
    }
    write_json(target / "launch.json", manifest)
    process = None
    stop_attempted = False

    def stop_engine(*, preserve_error: bool) -> None:
        nonlocal stop_attempted
        if process is None or stop_attempted:
            return
        stop_attempted = True
        try:
            manifest["shutdown"] = _stop_owned_process(process)
        except BaseException as exc:
            manifest["cleanup_errors"].append("shutdown:" + type(exc).__name__)
            if not preserve_error:
                raise

    def engine_exit_code() -> int | None:
        value = process.returncode if process is not None else None
        return value if type(value) is int else None

    try:
        with (target / "server.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, encoding="utf-8", errors="replace", bufsize=1,
                                       start_new_session=(os.name == "posix"), env=child_env)
            manifest["engine_pid"] = process.pid if type(process.pid) is int else None
            assert process.stdout is not None
            relay_errors = []

            def relay_output() -> None:
                file_open, console_open = True, True
                try:
                    for line in process.stdout:
                        if file_open:
                            try:
                                log.write(line)
                                log.flush()
                            except (OSError, ValueError) as exc:
                                relay_errors.append("server.log:" + type(exc).__name__)
                                file_open = False
                        if console_open:
                            try:
                                sys.stdout.write(line)
                                sys.stdout.flush()
                            except (OSError, ValueError) as exc:
                                relay_errors.append("console:" + type(exc).__name__)
                                console_open = False
                        # Keep draining even if either sink fails: abandoning
                        # this pipe can otherwise deadlock a live server.
                except (OSError, ValueError) as exc:
                    relay_errors.append("pipe:" + type(exc).__name__)

            # Continue draining server output during the graceful shutdown
            # handshake; closing the pipe first can break or block that path.
            relay = threading.Thread(target=relay_output, name="specpilot-log-relay", daemon=True)
            relay.start()
            try:
                if supervisor is None:
                    return_code = process.wait()
                    manifest["engine_exit_code"] = return_code
                else:
                    supervisor(process)
                    manifest["supervisor_completed"] = True
                    if process.poll() is not None:
                        raise RuntimeError("Supervised engine exited before shutdown was requested")
                    stop_engine(preserve_error=False)
                    if (manifest["shutdown"].get("forced_group_kill") is True
                            or manifest["shutdown"].get("graceful_requested") is not True):
                        raise RuntimeError("Supervised engine did not complete graceful shutdown")
                    if engine_exit_code() not in (0, -signal.SIGTERM):
                        raise RuntimeError("Supervised engine exited with an error during shutdown")
                    return_code = 0
            except KeyboardInterrupt:
                manifest["interrupted"] = True
                stop_engine(preserve_error=True)
                if supervisor is not None:
                    raise
                return_code = 130
            except BaseException:
                stop_engine(preserve_error=True)
                raise
            finally:
                active_error = sys.exception()
                manifest["log_relay_complete"] = False
                try:
                    relay.join(timeout=10)
                    manifest["log_relay_complete"] = not relay.is_alive() and not relay_errors
                    if not relay.is_alive():
                        process.stdout.close()
                except BaseException as exc:
                    manifest["cleanup_errors"].append("log_relay:" + type(exc).__name__)
                    if active_error is None:
                        raise
                finally:
                    manifest["log_relay_errors"] = relay_errors
                    observed_exit = engine_exit_code()
                    if observed_exit is not None:
                        manifest["engine_exit_code"] = observed_exit
    except BaseException as exc:
        stop_engine(preserve_error=True)
        manifest["error_type"] = type(exc).__name__
        manifest["finished_at_utc"] = _now()
        manifest["engine_exit_code"] = engine_exit_code()
        manifest["exit_code"] = 130 if isinstance(exc, KeyboardInterrupt) else 1
        try:
            write_json(target / "launch.json", manifest)
        except BaseException as write_error:
            exc.add_note("Launch manifest could not be finalized: " + type(write_error).__name__)
        raise
    manifest["finished_at_utc"] = _now()
    manifest["exit_code"] = return_code
    write_json(target / "launch.json", manifest)
    return return_code if return_code >= 0 else 128 - return_code

