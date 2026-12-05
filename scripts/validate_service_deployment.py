#!/usr/bin/env python3
"""Build and test the real Linux service container using only CPU HTTP fixtures.

Keys, verifier-bearing configuration and raw process output stay in a private
temporary directory. Only scanned evidence is eligible for the CI artifact.
Docker is required: missing Docker or any failed check produces a failed report,
never substituted or simulated container evidence.
"""
from __future__ import annotations

from collections import Counter
import argparse
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from specpilot import __version__
from specpilot.io import write_json
from specpilot.observability import replay_observations
from validate_service import (FALSE_CLAIMS, FRAGMENTS, MODEL, PRIVATE_ERROR, PROMPT,
                              RESPONSE_ID, now, wait_for)
from validate_tenancy import TenantClient, tenant_upstream


BASE_IMAGE = "python:3.12-slim-bookworm"
PORT = 18080
TENANT = "deployment-fixture"
SPOOFED_TENANT = "deployment-untrusted-tenant-canary"
LOG_MAX_BYTES = 1024
LOG_BACKUPS = 2
SUCCESS_REQUESTS = 16
SUMMARY = "service_deployment_validation.json"
UPLOAD_MANIFEST = "upload-manifest.json"
ROOT_CONTEXT_FILES = ("Dockerfile", ".dockerignore", "pyproject.toml", "README.md", "LICENSE")
METRIC_LINE = re.compile(r"([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})? ([^\s]+)\Z")
METRIC_LABEL = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="([^"\\]*)"(?:,|$)')


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def file_record(path, root):
    raw = path.read_bytes()
    return {"path": path.relative_to(root).as_posix(), "bytes": len(raw), "sha256": digest(raw)}


def check(report, name, value):
    report["checks"].append({"name": name, "passed": value is True})


def context_files(root):
    """Materialize only reviewed source types, even in a dirty working tree."""
    root = Path(root)
    paths = [root / name for name in ROOT_CONTEXT_FILES]
    paths.extend(sorted((root / "specpilot").glob("*.py")))
    paths.extend(sorted((root / "specpilot/integrations").glob("*.py")))
    paths.append(root / "specpilot/integrations/UPSTREAM_LICENSE")
    for path in paths:
        if (not path.is_file() or path.is_symlink()
                or any(parent.is_symlink() for parent in path.parents if parent != root.parent)):
            raise ValueError("Build context must contain regular source files without symlinks")
    return sorted(set(paths))


def parse_metrics(raw):
    """Parse the bounded labels used by this service; reject duplicate samples."""
    result = {}
    for line in raw.decode("utf-8", errors="strict").splitlines():
        if not line or line.startswith("#"):
            continue
        match = METRIC_LINE.fullmatch(line)
        if match is None:
            raise ValueError("Invalid Prometheus sample")
        name, label_text, value = match.groups()
        labels = {}
        consumed = 0
        for label in METRIC_LABEL.finditer(label_text or ""):
            if label.start() != consumed or label.group(1) in labels:
                raise ValueError("Invalid or duplicate metric label")
            labels[label.group(1)] = label.group(2)
            consumed = label.end()
        if consumed != len(label_text or ""):
            raise ValueError("Unsupported metric label encoding")
        number = float(value)
        if not math.isfinite(number) or number < 0:
            raise ValueError("Invalid service metric value")
        key = (name, tuple(sorted(labels.items())))
        if key in result:
            raise ValueError("Duplicate metric sample")
        result[key] = number
    if not result:
        raise ValueError("No Prometheus samples")
    return result


def sample(metrics, name, **labels):
    return metrics.get(("specpilot_service_" + name, tuple(sorted(labels.items()))))


def protect_artifacts(report, directory, canaries):
    """Remove injected canaries while retaining a failed privacy assertion."""
    secrets = tuple(value.encode("utf-8") for value in canaries if value)
    scanned = changed = removed_links = 0
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            path.unlink()
            removed_links += 1
            continue
        if not path.is_file():
            continue
        scanned += 1
        original = raw = path.read_bytes()
        for secret in secrets:
            raw = raw.replace(secret, b"[REDACTED_FIXTURE_CANARY]")
        if raw != original:
            changed += 1
            path.write_bytes(raw)
    original = encoded = json.dumps(report, allow_nan=False).encode()
    for secret in secrets:
        encoded = encoded.replace(secret, b"[REDACTED_FIXTURE_CANARY]")
    report_changed = encoded != original
    if report_changed:
        sanitized = json.loads(encoded)
        report.clear()
        report.update(sanitized)
    check(report, "retained_artifacts_contain_no_credentials_verifiers_or_body_canaries",
          changed == 0 and removed_links == 0 and not report_changed)
    report["privacy"] = {"scan_complete": True, "files_scanned": scanned,
        "files_requiring_redaction": changed, "report_required_redaction": report_changed,
        "symlinks_removed": removed_links, "secrets_included": False}


def seal_artifacts(directory):
    records = [file_record(path, directory) for path in sorted(directory.rglob("*"))
               if path.is_file() and path != directory / UPLOAD_MANIFEST]
    write_json(directory / UPLOAD_MANIFEST, {"schema_version": 1, "files": records})


def verify_artifacts(directory):
    """A separately invoked upload gate rejects interrupted scans or mutations."""
    directory = Path(directory).resolve()
    manifest = json.loads((directory / UPLOAD_MANIFEST).read_text())
    report = json.loads((directory / SUMMARY).read_text())
    if (set(manifest) != {"schema_version", "files"} or manifest.get("schema_version") != 1
            or report.get("safe_to_upload") is not True
            or report.get("privacy", {}).get("scan_complete") is not True
            or report.get("privacy", {}).get("secrets_included") is not False):
        raise ValueError("Artifact privacy scan was not completed")
    paths = list(directory.rglob("*"))
    if any(path.is_symlink() or not (path.is_file() or path.is_dir()) for path in paths):
        raise ValueError("Artifact contains an unsupported filesystem entry")
    actual = [file_record(path, directory) for path in sorted(paths)
              if path.is_file() and path != directory / UPLOAD_MANIFEST]
    if actual != manifest.get("files"):
        raise ValueError("Artifact files changed after the privacy scan")
    return True


class CommandFailure(RuntimeError):
    def __init__(self, returncode):
        super().__init__("A deployment command failed")
        self.returncode = returncode


def command(arguments, *, timeout=30, required=True, cwd=ROOT):
    result = subprocess.run(arguments, cwd=cwd, capture_output=True, timeout=timeout, check=False)
    if required and result.returncode:
        raise CommandFailure(result.returncode)
    return result


class DeploymentAcceptance:
    def __init__(self, output, image):
        self.output, self.image = output, image
        self.stage = "initializing"
        self.containers = []
        self.clients = []
        self.canaries = [MODEL, PROMPT, *FRAGMENTS, RESPONSE_ID, PRIVATE_ERROR, SPOOFED_TENANT]
        self.private = tempfile.TemporaryDirectory(prefix="specpilot-deployment-private-")
        self.private_root = Path(self.private.name)
        self.uid = os.getuid() or 10001
        self.gid = os.getgid() if os.getuid() else 10001
        self.state = self.private_root / "state"
        self.config_dir = self.private_root / "config"
        self.keys_dir = self.private_root / "keys"
        for path in (self.state, self.config_dir, self.keys_dir):
            path.mkdir(mode=0o700)
            if os.getuid() == 0:
                os.chown(path, self.uid, self.gid)
        self.keys = {}
        self.report = {"schema_version": 1, "validator": "linux-service-container-cpu-acceptance",
            "specpilot_version": __version__, "host_python_version": platform.python_version(),
            "contains_fixture_data": True, "source": "synthetic_http_and_linux_docker",
            "model_download_started": False, "model_execution_verified": False,
            "engine_abort_verified": False, **{name: False for name in FALSE_CLAIMS},
            "container_execution_verified": False, "fully_locked_dependencies": False,
            "bit_reproducibility_claimed": False, "multi_hour_soak_performed": False,
            "github_actions": os.environ.get("GITHUB_ACTIONS") == "true",
            "started_at_utc": now(), "finished_at_utc": None, "checks": [],
            "passed": False, "safe_to_upload": False}

    def stage_start(self, name):
        self.stage = name
        print(name, flush=True)

    def require(self, name, value):
        check(self.report, name, value)
        if value is not True:
            raise AssertionError(name)

    def docker(self, *arguments, **kwargs):
        return command(["docker", *arguments], **kwargs)

    def inspect(self, name):
        return json.loads(self.docker("inspect", name).stdout)[0]

    def baseline_flags(self):
        return ["--read-only", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
                "--user", f"{self.uid}:{self.gid}", "--workdir", "/tmp", "--tmpfs",
                "/tmp:rw,nosuid,nodev,noexec,size=16777216,mode=1777"]

    def source_and_build(self):
        self.stage_start("build-source-and-image")
        head = command(["git", "rev-parse", "HEAD"]).stdout.decode().strip()
        tree = command(["git", "rev-parse", "HEAD^{tree}"]).stdout.decode().strip()
        dirty = bool(command(["git", "status", "--porcelain", "--untracked-files=normal"]).stdout)
        self.report["source_context"] = {"git_head": head, "git_tree": tree, "working_tree_dirty": dirty,
            "source_version": __version__, "github": {key: os.environ.get(key) for key in (
                "GITHUB_REPOSITORY", "GITHUB_SHA", "GITHUB_REF", "GITHUB_RUN_ID",
                "GITHUB_RUN_ATTEMPT", "RUNNER_OS", "RUNNER_ARCH")},
            "artifact_name": os.environ.get("SPECPILOT_DEPLOYMENT_ARTIFACT")}
        if os.environ.get("GITHUB_REPOSITORY") and os.environ.get("GITHUB_RUN_ID"):
            self.report["source_context"]["workflow_run_url"] = (
                "https://github.com/" + os.environ["GITHUB_REPOSITORY"] + "/actions/runs/"
                + os.environ["GITHUB_RUN_ID"])
        if self.report["github_actions"]:
            self.require("github_actions_source_is_clean", dirty is False)
            self.require("github_actions_head_matches_checked_out_commit", head == os.environ.get("GITHUB_SHA"))
        paths = context_files(ROOT)
        context = self.private_root / "build-context"
        context.mkdir(mode=0o700)
        for source in paths:
            target = context / source.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        write_json(self.output / "build-context.json", {"files": [file_record(p, ROOT) for p in paths],
            "scope": "Dockerfile, dockerignore, project metadata, README, licenses and Python package source",
            "runtime_state_configuration_keys_models_git_metadata_included": False})
        self.require("linux_host", platform.system() == "Linux")
        self.require("docker_executable_available", shutil.which("docker") is not None)
        server = json.loads(self.docker("version", "--format", "{{json .Server}}").stdout)
        self.report["docker_server"] = {key: server.get(key) for key in ("Version", "ApiVersion", "Os", "Arch")}
        self.require("linux_docker_daemon", server.get("Os") == "linux")
        self.docker("pull", BASE_IMAGE, timeout=300)
        base = json.loads(self.docker("image", "inspect", BASE_IMAGE).stdout)[0]
        refs = [ref for ref in base.get("RepoDigests", [])
                if re.fullmatch(r"(?:docker\.io/library/)?python@sha256:[0-9a-f]{64}", ref)]
        self.require("pulled_official_base_has_observed_digest", bool(refs))
        base_ref = refs[0]
        self.report["base_image"] = {"requested_tag": BASE_IMAGE, "resolved_digest": base_ref,
            "image_id": base["Id"], "os": base["Os"], "architecture": base["Architecture"]}
        built = self.docker("build", "--pull", "--build-arg", f"PYTHON_BASE={base_ref}",
            "--build-arg", f"VCS_REF={head}", "--build-arg", f"SPECPILOT_VERSION={__version__}",
            "--tag", self.image, str(context), timeout=600, required=False)
        self.report["build"] = {"exit_code": built.returncode,
            "stdout_bytes": len(built.stdout), "stdout_sha256": digest(built.stdout),
            "stderr_bytes": len(built.stderr), "stderr_sha256": digest(built.stderr)}
        self.require("actual_image_build_succeeded", built.returncode == 0)
        info = json.loads(self.docker("image", "inspect", self.image).stdout)[0]
        labels = info["Config"].get("Labels") or {}
        identity = {"image_id": info["Id"], "repo_digests": info.get("RepoDigests", []),
            "created": info["Created"], "os": info["Os"], "architecture": info["Architecture"],
            "default_user": info["Config"]["User"], "entrypoint": info["Config"]["Entrypoint"],
            "command": info["Config"]["Cmd"], "stop_signal": info["Config"].get("StopSignal"),
            "labels": {key: labels.get(key) for key in ("org.opencontainers.image.version",
                "org.opencontainers.image.revision", "org.opencontainers.image.base.name")}}
        write_json(self.output / "image-identity.json", identity)
        self.image_id = info["Id"]
        self.require("image_identity_is_content_addressed", bool(re.fullmatch(r"sha256:[0-9a-f]{64}", self.image_id)))
        self.require("image_version_and_revision_match_source",
            labels.get("org.opencontainers.image.version") == __version__
            and labels.get("org.opencontainers.image.revision") == head
            and labels.get("org.opencontainers.image.base.name") == base_ref)
        self.require("image_defaults_to_nonroot", info["Config"]["User"] == "10001:10001")
        self.require("exec_entrypoint_has_no_shell", info["Config"]["Entrypoint"] ==
                     ["python", "-m", "specpilot", "service", "managed"])
        self.require("image_stop_signal_is_sigterm", info["Config"].get("StopSignal") == "SIGTERM")
        probe = """import importlib.metadata as m, json, os, platform, subprocess, specpilot
packages = sorted(({'name': d.metadata['Name'], 'version': d.version} for d in m.distributions()), key=lambda x: x['name'].lower())
os_packages = subprocess.run(['dpkg-query', '-W', '-f=${Package}\\t${Version}\\n'], capture_output=True, text=True, check=True).stdout.splitlines()
print(json.dumps({'version': specpilot.__version__, 'distribution_version': m.version('specpilot-infra'), 'python_version': platform.python_version(), 'uid': os.getuid(), 'module_path': specpilot.__file__, 'python_packages': packages, 'os_packages': os_packages}))
"""
        installed = json.loads(self.docker("run", "--rm", "--network", "none", *self.baseline_flags(),
            "--entrypoint", "python", self.image_id, "-c", probe).stdout)
        write_json(self.output / "installed-packages.json", installed)
        self.require("installed_wheel_version_matches_source", installed["version"] == __version__
                     and installed["distribution_version"] == __version__)
        packages = {p["name"].lower().replace("_", "-"): p["version"] for p in installed["python_packages"]}
        self.require("pinned_service_dependencies_installed", packages.get("httpx") == "0.28.1"
                     and packages.get("uvicorn") == "0.52.1")
        self.require("no_model_engine_or_gpu_python_dependencies", not any(
            name in {"sglang", "torch", "triton", "transformers", "tokenizers"}
            or name.startswith("nvidia-") for name in packages))

    def credentials(self, upstream):
        self.stage_start("ephemeral-bearer-credentials")
        verifiers = {}
        for role in ("admin", "tenant", "unknown"):
            filename = role + ".json"
            generated = self.docker("run", "--rm", "--network", "none", *self.baseline_flags(),
                "--mount", f"type=bind,source={self.keys_dir},target=/keys",
                "--entrypoint", "python", self.image_id, "-m", "specpilot", "service", "keygen",
                "--output", "/keys/" + filename)
            path = self.keys_dir / filename
            key = json.loads(path.read_text())
            self.keys[role], verifiers[role] = key["token"], key["token_sha256"]
            self.canaries.extend((key["token"], key["token_sha256"]))
            self.require(role + "_keygen_is_private_and_does_not_print_plaintext",
                stat.S_IMODE(path.stat().st_mode) == 0o600
                and key["token"].encode() not in generated.stdout
                and key["token_sha256"] == digest(key["token"].encode())
                and re.fullmatch(r"[A-Za-z0-9_-]{43,128}", key["token"]) is not None)
            path.unlink()
        upstream.canaries = list(self.keys.values()) + list(verifiers.values())
        configuration = {"schema_version": 1,
            "upstream_base_url": f"http://127.0.0.1:{upstream.server_address[1]}", "model": MODEL,
            "max_active_requests": 1, "max_queued_requests": 1, "request_timeout_s": 30,
            "max_request_bytes": 8192, "max_output_tokens": 32, "shutdown_timeout_s": 1,
            "operational_log": {"max_bytes": LOG_MAX_BYTES, "backup_count": LOG_BACKUPS},
            "access": {"mode": "bearer", "admin_token_sha256": [verifiers["admin"]],
                "tenants": [{"tenant_id": TENANT, "token_sha256": [verifiers["tenant"]],
                    "max_active_requests": 1, "max_queued_requests": 1, "request_timeout_s": 30,
                    "max_request_bytes": 8192, "max_output_tokens": 32,
                    "requests_per_minute": 6000, "burst": 100}]}}
        path = self.config_dir / "service.json"
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o400)
        with os.fdopen(descriptor, "w") as stream:
            json.dump(configuration, stream, allow_nan=False)
        if os.getuid() == 0:
            os.chown(path, self.uid, self.gid)
        self.require("private_inputs_outside_retained_artifacts",
            not self.private_root.is_relative_to(self.output) and not self.output.is_relative_to(self.private_root))

    def start(self, *, duplicate=False):
        name = "specpilot-deployment-" + uuid.uuid4().hex
        self.containers.append(name)
        arguments = ["run", "--detach", "--name", name, "--network", "host", *self.baseline_flags(),
            "--pids-limit", "64", "--memory", "256m", "--cpus", "1", "--stop-timeout", "8",
            "--log-driver", "json-file", "--log-opt", "max-size=1m", "--log-opt", "max-file=2",
            "--mount", f"type=bind,source={self.config_dir},target=/config,readonly",
            "--mount", f"type=bind,source={self.state},target=/state"]
        if duplicate:
            with socket.socket() as reservation:
                reservation.bind(("127.0.0.1", 0))
                port = reservation.getsockname()[1]
            arguments.extend(("--no-healthcheck", self.image_id, "--config", "/config/service.json",
                              "--state-dir", "/state", "--port", str(port)))
        else:
            arguments.append(self.image_id)
        self.docker(*arguments)
        return name

    def get(self, path, role=None):
        connection = http.client.HTTPConnection("127.0.0.1", PORT, timeout=.75)
        headers = {"Connection": "close"}
        if role is not None:
            headers["Authorization"] = "Bearer " + self.keys[role]
        try:
            connection.request("GET", path, headers=headers)
            response = connection.getresponse()
            return response.status, response.read(), dict(response.getheaders())
        finally:
            connection.close()

    def ready(self, name):
        def poll():
            try:
                status, raw, _ = self.get("/readyz")
                return json.loads(raw) if status == 200 else None
            except (OSError, http.client.HTTPException):
                return None
        value = wait_for(poll, timeout=15, label="container readiness")
        self.require("readiness_is_gateway_only", value.get("status") == "ready"
                     and value.get("upstream_verified") is False)
        healthy = wait_for(lambda: self.inspect(name)["State"].get("Health", {}).get("Status") == "healthy",
                           timeout=12, label="Docker healthcheck")
        self.require("docker_healthcheck_observed_healthy", healthy is True)
        self.report["container_execution_verified"] = True

    def status(self, *, active=0, queued=0):
        def poll():
            status, raw, _ = self.get("/status", "admin")
            value = json.loads(raw)
            gate = value.get("admission", {})
            return value if status == 200 and gate.get("active") == active and gate.get("queued") == queued else None
        return wait_for(poll, timeout=8, label="container admission state")

    def open(self, mode="success", role="tenant"):
        request = TenantClient(PORT, mode, token=self.keys[role] if role else None,
                               extra_headers=(("x-tenant-id", SPOOFED_TENANT),))
        self.clients.append(request)
        return request

    def wire(self, request, name, expected):
        status, raw = request.read()
        done = b"data: [DONE]" in raw
        self.require(name, status == expected and done == (expected == 200)
            and PRIVATE_ERROR.encode() not in raw
            and (expected != 200 or all(fragment.encode() in raw for fragment in FRAGMENTS)))
        self.report.setdefault("wire", []).append({"case": name, "status": status,
            "bytes": len(raw), "sha256": digest(raw), "done_present": done})
        request.close()

    def runtime_security(self, name):
        self.stage_start("actual-container-security")
        probe = """import errno, json, os, pathlib, stat
fields = dict(line.split(':', 1) for line in pathlib.Path('/proc/1/status').read_text().splitlines() if ':' in line)
def writable(path):
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except OSError as exc:
        return {'write_succeeded': False, 'errno': exc.errno}
    else:
        os.close(fd)
        os.unlink(path)
        return {'write_succeeded': True, 'errno': None}
value = {'uid': os.getuid(), 'pid1_uid': [int(x) for x in fields['Uid'].split()], 'pid1_command': pathlib.Path('/proc/1/cmdline').read_bytes().rstrip(b'\\0').decode().split('\\0'), 'no_new_privs': int(fields['NoNewPrivs']), 'effective_capabilities': int(fields['CapEff'], 16), 'bounding_capabilities': int(fields['CapBnd'], 16), 'rootfs_readonly': bool(os.statvfs('/').f_flag & os.ST_RDONLY), 'config_readonly': bool(os.statvfs('/config').f_flag & os.ST_RDONLY), 'state_readonly': bool(os.statvfs('/state').f_flag & os.ST_RDONLY), 'state_mode': stat.S_IMODE(os.stat('/state').st_mode), 'state_uid': os.stat('/state').st_uid, 'root_write_probe': writable('/readonly-acceptance-probe'), 'config_write_probe': writable('/config/readonly-acceptance-probe'), 'state_write_probe': writable('/state/.acceptance-probe'), 'tmp_write_probe': writable('/tmp/acceptance-probe')}
print(json.dumps(value))
"""
        result = json.loads(self.docker("exec", name, "python", "-c", probe).stdout)
        inspected = self.inspect(name)
        host = inspected["HostConfig"]
        mounts = {item["Destination"]: {"type": item["Type"], "writable": item["RW"]}
                  for item in inspected["Mounts"]}
        result["docker_configuration"] = {"network_mode": host["NetworkMode"],
            "readonly_rootfs": host["ReadonlyRootfs"], "cap_drop": host["CapDrop"],
            "security_options": host["SecurityOpt"], "tmpfs": host["Tmpfs"], "mounts": mounts,
            "log_configuration": host["LogConfig"], "actual_image_id": inspected["Image"]}
        write_json(self.output / "runtime-security.json", result)
        self.require("actual_service_process_is_nonroot", result["uid"] != 0
                     and all(uid == self.uid for uid in result["pid1_uid"]))
        self.require("python_service_is_pid1", result["pid1_command"][:5] ==
                     ["python", "-m", "specpilot", "service", "managed"])
        self.require("actual_rootfs_and_config_readonly", result["rootfs_readonly"] is True
            and result["config_readonly"] is True
            and result["root_write_probe"]["write_succeeded"] is False
            and result["config_write_probe"]["write_succeeded"] is False)
        self.require("private_owned_state_and_tmp_writable", result["state_readonly"] is False
            and result["state_mode"] == 0o700 and result["state_uid"] == self.uid
            and result["state_write_probe"]["write_succeeded"] is True
            and result["tmp_write_probe"]["write_succeeded"] is True)
        self.require("actual_capabilities_dropped_and_no_new_privileges", result["no_new_privs"] == 1
            and result["effective_capabilities"] == result["bounding_capabilities"] == 0)
        self.require("host_network_and_hardened_mounts", host["NetworkMode"] == "host"
            and host["ReadonlyRootfs"] is True and "ALL" in host["CapDrop"]
            and mounts["/config"]["writable"] is False and mounts["/state"]["writable"] is True
            and "/tmp" in host["Tmpfs"] and inspected["Image"] == self.image_id)

    def metrics(self, directory, *, completed, active=0, queued=0):
        status, raw, headers = self.get("/metrics", "admin")
        self.require("admin_metrics_is_prometheus", status == 200
                     and headers.get("content-type", "").startswith("text/plain"))
        parsed = parse_metrics(raw)
        self.require("metrics_match_observed_successes", sample(parsed, "requests_completed_total") == completed
            and sample(parsed, "tenant_requests_completed_total", tenant_id=TENANT) == completed
            and sample(parsed, "request_duration_seconds_count", outcome="completed") == completed
            and sample(parsed, "tenant_request_duration_seconds_count", tenant_id=TENANT, outcome="completed") == completed)
        self.require("metrics_match_live_admission", sample(parsed, "ready") == 1
            and sample(parsed, "admission_active") == active and sample(parsed, "admission_queued") == queued
            and sample(parsed, "tenant_admission_active", tenant_id=TENANT) == active
            and sample(parsed, "tenant_admission_queued", tenant_id=TENANT) == queued)
        self.require("metrics_have_only_bounded_public_labels", all(
            set(dict(labels)) <= {"tenant_id", "state", "outcome", "le"}
            and ("tenant_id" not in dict(labels) or dict(labels)["tenant_id"] == TENANT)
            for _, labels in parsed) and len(parsed) < 2000)
        self.require("metrics_contain_no_secrets_or_body_canaries", not any(c.encode() in raw for c in self.canaries))
        directory.mkdir(parents=True, exist_ok=True)
        (directory / ("metrics-active.prom" if active else "metrics-idle.prom")).write_bytes(raw)

    def stop(self, name, label):
        started = time.monotonic()
        self.docker("stop", "--time", "8", name, timeout=12)
        elapsed = time.monotonic() - started
        state = self.inspect(name)["State"]
        result = {"exit_code": state["ExitCode"], "oom_killed": state["OOMKilled"],
                  "running": state["Running"], "stop_elapsed_s": elapsed}
        self.report.setdefault("shutdowns", []).append({"run": label, **result})
        self.require(label + "_sigterm_without_forced_kill", state["ExitCode"] in (0, 143)
                     and state["OOMKilled"] is False and state["Running"] is False and elapsed < 10)

    def run_directories(self):
        return sorted(path for path in (self.state / "runs").iterdir() if path.is_dir())

    def audit(self, run, label, *, expected_requests, expected_attempts, completed):
        self.stage_start(label + "-capture-replay-and-retention")
        retained = self.output / label
        retained.mkdir(parents=True, exist_ok=True)
        final = json.loads((run / "run.json").read_text())
        self.require(label + "_closed_complete_capture", final.get("status") == "closed"
            and final.get("failure") is None and final.get("cleanup_complete") is True
            and final.get("capture_complete") is True and final.get("passed") is True)
        self.require(label + "_all_capacity_released", all(final["admission"].get(key) == 0
            for key in ("active", "queued", "live_tickets")) and final["admission"].get("accepting") is False)
        counters = final["counters"]
        self.require(label + "_wire_and_service_counts_agree", counters.get("requests_seen") == expected_requests
            and counters.get("requests_completed") == completed
            and counters.get("requests_failed") == expected_requests - completed
            and counters.get("recording_failures") == counters.get("cleanup_failures") == 0)
        projection = {key: final[key] for key in ("schema_version", "status", "run_id", "specpilot_version",
            "admission", "counters", "failure", "cleanup_complete", "capture_complete", "passed")}
        projection.update(source_run_json_bytes=(run / "run.json").stat().st_size,
                          source_run_json_sha256=digest((run / "run.json").read_bytes()),
                          projection_omits_configuration=True)
        write_json(retained / "run-summary.json", projection)
        observations = run / "observations"
        before = [file_record(path, observations) for path in sorted(observations.iterdir()) if path.is_file()]
        replay = replay_observations(observations, timeout_s=10)
        self.require(label + "_replay_accepted", all(replay.get(key) is True for key in ("valid", "passed", "capture_complete")))
        counts = replay["counts"]
        self.require(label + "_replay_counts_match_wire", counts["requests_registered"] == expected_requests
            and counts["requests_finished"] == expected_requests
            and counts["requests_completed"] == completed
            and counts["attempts_started"] == counts["attempts_finished"] == expected_attempts
            and counts["requests_incomplete"] == counts["attempts_incomplete"] == 0
            and replay["known_completion_tokens"] == completed * 3)
        self.require(label + "_replay_disclaims_engine_and_gpu_claims", all(replay.get(key) is False for key in FALSE_CLAIMS))
        installed_replay = self.docker("run", "--rm", "--network", "none", *self.baseline_flags(),
            "--mount", f"type=bind,source={observations},target=/observations,readonly",
            "--entrypoint", "python", self.image_id, "-m", "specpilot", "observe", "replay",
            "--run-dir", "/observations", timeout=20)
        self.require(label + "_installed_image_cli_replays_same_capture", json.loads(installed_replay.stdout) == replay)
        after = [file_record(path, observations) for path in sorted(observations.iterdir()) if path.is_file()]
        self.require(label + "_replay_preserves_original_audit_bytes", before == after)
        target = retained / "observations"
        target.mkdir()
        for filename in ("events.jsonl", "journal.json"):
            shutil.copyfile(observations / filename, target / filename)
        write_json(retained / "replayed.json", replay)
        events = [json.loads(line) for line in (observations / "events.jsonl").read_bytes().splitlines()]
        outcomes = Counter(e["data"]["outcome"] for e in events if e["kind"] == "request_finished")
        self.require(label + "_request_terminals_match_lifecycle", outcomes.get("completed") == completed
            and set(outcomes) <= {"completed", "cancelled", "service_unavailable"})
        self.require(label + "_observations_are_authenticated_schema", bool(events)
                     and all(event.get("schema_version") == 3 for event in events))
        self.report.setdefault("runs", []).append({"label": label, "run_directory": run.name,
            "run_id": final["run_id"], "request_outcomes": dict(outcomes), "counts": counts})
        operational = run / "operational"
        files = sorted(operational.glob("events.jsonl*"))
        records = [file_record(path, run) for path in files]
        self.require(label + "_operational_logs_stay_within_bounds", 0 < len(files) <= LOG_BACKUPS + 1
            and all(item["bytes"] <= LOG_MAX_BYTES for item in records)
            and sum(item["bytes"] for item in records) <= LOG_MAX_BYTES * (LOG_BACKUPS + 1))
        if label == "first-run":
            self.require("operational_rotation_observed", {path.name for path in files} ==
                         {"events.jsonl", "events.jsonl.1", "events.jsonl.2"})
        (retained / "operational").mkdir()
        verified_segments = []
        for path in files:
            raw = path.read_bytes()
            for line in raw.splitlines():
                json.loads(line)
            verified_segments.append({"file": path.name, "bytes": len(raw),
                                      "records": len(raw.splitlines()), "sha256": digest(raw)})
            shutil.copyfile(path, retained / "operational" / path.name)
        metadata = final.get("operational_log", {})
        self.require(label + "_operational_metadata_matches_actual_files", metadata.get("passed") is True
            and metadata.get("status") == "closed" and metadata.get("failure") is None
            and metadata.get("config") == {"max_bytes": LOG_MAX_BYTES, "backup_count": LOG_BACKUPS}
            and sorted(metadata.get("files", []), key=lambda value: value["file"]) == verified_segments
            and metadata.get("total_records") == expected_requests + 3
            and metadata.get("retained_records", -1) + metadata.get("dropped_records", -1) == expected_requests + 3
            and metadata.get("retained_bytes") == sum(value["bytes"] for value in verified_segments))
        self.require(label + "_operational_files_are_private", stat.S_IMODE(operational.stat().st_mode) == 0o700
                     and all(stat.S_IMODE(path.stat().st_mode) == 0o600 for path in files))
        if label == "first-run":
            self.require("operational_rotation_accounts_for_dropped_records", metadata.get("rotations", 0) > LOG_BACKUPS
                         and metadata.get("dropped_records", 0) > 0)
        write_json(retained / "operational-files.json", {"max_bytes": LOG_MAX_BYTES,
            "backup_count": LOG_BACKUPS, "files": records, "source_metadata": metadata})

    def exercise(self):
        self.source_and_build()
        # Avoid accidentally observing an unrelated listener at the contract port.
        with socket.socket() as reservation:
            reservation.bind(("127.0.0.1", PORT))
        with tenant_upstream() as upstream:
            self.credentials(upstream)
            self.stage_start("container-start-and-readiness")
            name = self.start()
            self.ready(name)
            self.require("readiness_does_not_contact_upstream", not upstream.snapshot())
            status, health, _ = self.get("/healthz")
            self.require("public_health_is_minimal", status == 200
                         and not {"admission", "counters", "access", "run_id"}.intersection(json.loads(health)))
            self.runtime_security(name)
            self.stage_start("exclusive-state-ownership")
            initial_runs = self.run_directories()
            self.require("first_start_created_one_run", len(initial_runs) == 1)
            duplicate = self.start(duplicate=True)
            waited = self.docker("wait", duplicate, timeout=8)
            self.require("duplicate_state_owner_rejected_before_new_run", int(waited.stdout) != 0
                         and self.run_directories() == initial_runs and self.get("/readyz")[0] == 200)
            self.stage_start("bearer-roles-and-prometheus")
            for path, role, expected in (("/status", None, 401), ("/metrics", None, 401),
                ("/metrics", "unknown", 401), ("/metrics", "tenant", 403)):
                actual, _, _ = self.get(path, role)
                self.require(path + "_role_" + str(role), actual == expected)
            for role, expected in ((None, 401), ("unknown", 401), ("admin", 403)):
                self.wire(self.open(role=role), "generation_role_" + str(role), expected)
            self.require("auth_rejections_do_not_reach_upstream", not upstream.snapshot())
            for index in range(SUCCESS_REQUESTS):
                self.wire(self.open(), "successful_generation_" + str(index + 1), 200)
            self.status()
            self.metrics(self.output / "first-run", completed=SUCCESS_REQUESTS)
            self.stage_start("sigterm-with-active-and-queued-requests")
            hold = self.open("hold")
            self.require("partial_stream_delivered_before_sigterm", FRAGMENTS[0].encode() in hold.first_event())
            self.status(active=1)
            self.open()
            self.status(active=1, queued=1)
            self.require("queued_request_not_sent_upstream", len(upstream.snapshot()) == SUCCESS_REQUESTS + 1)
            self.metrics(self.output / "first-run", completed=SUCCESS_REQUESTS, active=1, queued=1)
            self.stop(name, "first-run")
            wait_for(lambda: upstream.snapshot()[-1].get("disconnected"), timeout=5, label="upstream disconnect after SIGTERM")
            self.require("sigterm_closed_upstream_http", upstream.snapshot()[-1].get("disconnected") is True)
            for client in self.clients:
                client.close()
            self.clients.clear()
            first = initial_runs[0]
            self.audit(first, "first-run", expected_requests=SUCCESS_REQUESTS + 2,
                       expected_attempts=SUCCESS_REQUESTS + 1, completed=SUCCESS_REQUESTS)
            preserved = [file_record(path, first) for path in sorted(first.rglob("*")) if path.is_file()]
            self.stage_start("restart-preserves-prior-audit")
            self.docker("start", name)
            self.ready(name)
            second_runs = self.run_directories()
            self.require("restart_created_distinct_run_directory", len(second_runs) == 2
                         and first in second_runs and len({path.name for path in second_runs}) == 2)
            second = next(path for path in second_runs if path != first)
            fresh = self.status()
            self.require("restart_has_fresh_live_counters", fresh["counters"]["requests_seen"] == 0
                         and fresh["run_id"] != self.report["runs"][0]["run_id"])
            self.wire(self.open(), "generation_after_restart", 200)
            self.status()
            self.metrics(self.output / "second-run", completed=1)
            self.stop(name, "second-run")
            self.audit(second, "second-run", expected_requests=1, expected_attempts=1, completed=1)
            unchanged = [file_record(path, first) for path in sorted(first.rglob("*")) if path.is_file()]
            self.require("restart_preserved_every_prior_audit_byte", preserved == unchanged)
            snapshot = upstream.snapshot()
            self.require("actual_upstream_requests_match_expected", len(snapshot) == SUCCESS_REQUESTS + 2
                         and all(record["valid"] for record in snapshot)
                         and all(not record.get("fixture_wait_expired") for record in snapshot))
            self.require("credentials_and_tenant_selectors_not_forwarded", all(
                not record["authorization_present"] and not record["tenant_selector_present"]
                and not record["credential_canary_present"] for record in upstream.header_records))
            self.report["upstream"] = {"requests": snapshot, "header_checks": upstream.header_records}

    def cleanup(self):
        for client in self.clients:
            client.close()
        if shutil.which("docker") is not None:
            for name in reversed(self.containers):
                try:
                    raw = self.docker("logs", name, required=False)
                    check(self.report, "container_output_retrieved_for_privacy_scan", raw.returncode == 0)
                    leaked = any(c.encode() in raw.stdout + raw.stderr for c in self.canaries)
                    check(self.report, "container_output_contains_no_credentials_or_body_canaries", not leaked)
                    self.report.setdefault("container_output", []).append({
                        "stdout_bytes": len(raw.stdout), "stdout_sha256": digest(raw.stdout),
                        "stderr_bytes": len(raw.stderr), "stderr_sha256": digest(raw.stderr),
                        "credential_or_body_canary_present": leaked})
                except (OSError, subprocess.SubprocessError):
                    check(self.report, "container_output_retrieved_for_privacy_scan", False)
                # Teardown must still run when collecting Docker logs times out.
                try:
                    removed = self.docker("rm", "--force", name, required=False)
                    check(self.report, "owned_container_removed", removed.returncode == 0)
                except (OSError, subprocess.SubprocessError):
                    check(self.report, "owned_container_removed", False)
        self.private.cleanup()
        check(self.report, "ephemeral_private_inputs_removed", not self.private_root.exists())

    def finish(self):
        protect_artifacts(self.report, self.output, self.canaries)
        self.report["finished_at_utc"] = now()
        self.report["checks_run"] = len(self.report["checks"])
        self.report["checks_passed"] = sum(item["passed"] for item in self.report["checks"])
        self.report["passed"] = bool(self.report["checks"]) and all(item["passed"] for item in self.report["checks"]) and "failure" not in self.report
        self.report["status"] = "passed" if self.report["passed"] else "failed"
        self.report["artifacts"] = [file_record(path, self.output) for path in sorted(self.output.rglob("*")) if path.is_file()]
        self.report["safe_to_upload"] = True
        write_json(self.output / SUMMARY, self.report)
        # This final scan includes the serialized summary and its file references.
        if any(canary.encode() in path.read_bytes() for path in self.output.rglob("*")
               if path.is_file() for canary in self.canaries):
            raise RuntimeError("Final artifact privacy check failed")
        seal_artifacts(self.output)
        verify_artifacts(self.output)
        print("service deployment: " + self.report["status"], flush=True)
        return 0 if self.report["passed"] else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--output-dir", help="New directory for scanned container acceptance evidence")
    action.add_argument("--verify-artifacts", help="Verify the completed privacy scan and upload manifest")
    parser.add_argument("--image", default="specpilot-service:dev9-acceptance", help="Local tag for the image built in this run")
    args = parser.parse_args(argv)
    if args.verify_artifacts:
        try:
            verify_artifacts(args.verify_artifacts)
        except (OSError, ValueError, TypeError, KeyError):
            print("Artifact upload blocked: scan missing, incomplete, or changed.", file=sys.stderr)
            return 1
        print("Sanitized artifact manifest verified.")
        return 0
    if re.fullmatch(r"[a-z0-9][a-z0-9._/-]*(?::[A-Za-z0-9][A-Za-z0-9._-]{0,127})?", args.image) is None:
        parser.error("--image must be a local Docker image tag")
    output = Path(args.output_dir).expanduser().resolve()
    try:
        output.mkdir(parents=True, exist_ok=False, mode=0o700)
    except OSError as exc:
        parser.error("output directory must be new and writable (" + type(exc).__name__ + ")")
    acceptance = DeploymentAcceptance(output, args.image)
    try:
        acceptance.exercise()
    except Exception as exc:
        acceptance.report["failure"] = {"stage": acceptance.stage, "type": type(exc).__name__}
        if isinstance(exc, CommandFailure):
            acceptance.report["failure"]["exit_code"] = exc.returncode
    finally:
        try:
            acceptance.cleanup()
        except Exception as exc:
            acceptance.report["cleanup_failure"] = {"type": type(exc).__name__}
            check(acceptance.report, "cleanup_completed", False)
    return acceptance.finish()


if __name__ == "__main__":
    raise SystemExit(main())
