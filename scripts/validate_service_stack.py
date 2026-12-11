#!/usr/bin/env python3
"""Exercise real TLS, Prometheus and Grafana containers with CPU HTTP fixtures.

This bounded functional protocol is not a two-hour soak. Private certificates,
credentials, configuration and raw process output stay outside retained evidence.
Missing Docker is a failure, never substituted by simulated integration results.
"""
from __future__ import annotations

from collections import Counter
import argparse
import base64
import http.client
import json
import math
import os
from pathlib import Path
import re
import runpy
import secrets
import shutil
import socket
import ssl
import subprocess
import sys
import time
from urllib.parse import urlencode
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from specpilot.io import write_json
from specpilot.observability import replay_observations
from validate_service import ClientRequest, FRAGMENTS, PRIVATE_ERROR, now, payload, wait_for
from validate_service_deployment import (CommandFailure, DeploymentAcceptance, LOG_BACKUPS,
    LOG_MAX_BYTES, PORT, SPOOFED_TENANT, TENANT, UPLOAD_MANIFEST, check, command, digest,
    file_record, parse_metrics, protect_artifacts, sample, seal_artifacts)
from validate_tenancy import tenant_upstream


SUMMARY = "service_stack_validation.json"
HTTPS_PORT, PROMETHEUS_PORT, GRAFANA_PORT = 18443, 19090, 13000
JOB, ALERT = "specpilot-service", "SpecPilotScrapeUnavailable"
DASHBOARD_UID, DATASOURCE_UID = "specpilot-service", "specpilot-prometheus"
# Selected from the official stable release pages on 2026-12-07. Every execution
# pulls these tags and records registry-observed digests; no digest is invented.
MONITOR_IMAGES = {"proxy": "nginx:1.30.8", "prometheus": "prom/prometheus:v3.16.0",
                  "grafana": "grafana/grafana:13.3.2"}
RELEASE_SOURCES = {"proxy": "https://nginx.org/en/download.html",
    "prometheus": "https://prometheus.io/download/",
    "grafana": "https://grafana.com/grafana/download?edition=oss&platform=docker"}
PUBLIC_CONFIGS = ("nginx.conf", "monitoring/prometheus/prometheus.yml",
    "monitoring/prometheus/rules.yml", "monitoring/grafana/grafana.ini",
    "monitoring/grafana/provisioning/datasources/specpilot.yml",
    "monitoring/grafana/provisioning/dashboards/specpilot.yml",
    "monitoring/grafana/dashboards/specpilot.json")


def vector_value(value, *, labels):
    """Require one finite, nonnegative instant-vector sample with known labels."""
    try:
        data = value["data"]
        rows = data["result"]
        if (value["status"] != "success" or data["resultType"] != "vector"
                or len(rows) != 1 or any(rows[0]["metric"].get(k) != v for k, v in labels.items())
                or len(rows[0]["value"]) != 2):
            raise ValueError
        timestamp, raw = rows[0]["value"]
        if type(timestamp) not in (int, float) or not math.isfinite(timestamp) or timestamp <= 0:
            raise ValueError
        number = float(raw)
        if not isinstance(raw, str) or not math.isfinite(number) or number < 0:
            raise ValueError
        return number
    except (KeyError, TypeError, IndexError, ValueError, OverflowError):
        raise ValueError("Expected one finite Prometheus vector sample") from None


def grafana_value(value):
    """Read one numeric instant-query sample from the actual backend frame."""
    try:
        results = value["results"]
        result = results["A"]
        frames = result["frames"]
        if (set(results) != {"A"} or result.get("error") or result.get("status", 200) != 200
                or len(frames) != 1 or frames[0]["schema"]["refId"] != "A"):
            raise ValueError
        fields, columns = frames[0]["schema"]["fields"], frames[0]["data"]["values"]
        if len(fields) != len(columns) or any(len(column) != 1 for column in columns):
            raise ValueError
        values = [column[0] for field, column in zip(fields, columns) if field["type"] == "number"]
        if len(values) != 1 or type(values[0]) not in (int, float) or not math.isfinite(values[0]) or values[0] < 0:
            raise ValueError
        return values[0]
    except (KeyError, TypeError, IndexError, ValueError, OverflowError):
        raise ValueError("Expected one finite Grafana backend frame sample") from None


def diagnostic_excerpt(raw, canaries, *, limit=8192):
    """Redact before truncation so a boundary cannot retain a credential prefix."""
    safe = raw
    for secret in canaries:
        if secret:
            safe = safe.replace(secret.encode(), b"[REDACTED_FIXTURE_CANARY]")
    return {"text": safe[:limit].decode("utf-8", errors="replace"),
            "truncated": len(safe) > limit, "canary_present": safe != raw}


def verify_artifacts(directory):
    """Verify the stack summary and the shared deployment hash-sealed manifest."""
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


class TLSClient(ClientRequest):
    def __init__(self, context, mode, *, token=None, raw=None, timeout_ms=None, partial=False):
        self.connection = http.client.HTTPSConnection("127.0.0.1", HTTPS_PORT,
                                                     context=context, timeout=8)
        self.response, self.prefix = None, b""
        body = json.dumps(payload(mode)).encode() if raw is None else raw
        headers = {"Content-Type": "application/json", "Connection": "close",
                   "Content-Length": str(len(body)), "x-tenant-id": SPOOFED_TENANT}
        if token is not None:
            headers["Authorization"] = "Bearer " + token
        if timeout_ms is not None:
            headers["x-specpilot-timeout-ms"] = str(timeout_ms)
        self.connection.putrequest("POST", "/v1/chat/completions")
        for name, value in headers.items():
            self.connection.putheader(name, value)
        self.connection.endheaders(body[:8] if partial else body)
        self.transport = self.connection.sock


class StackAcceptance(DeploymentAcceptance):
    def __init__(self, output, image, cycles=3):
        super().__init__(output, image)
        self.cycles = cycles
        self.project = "specpilot-stack-" + uuid.uuid4().hex
        self.one_offs = set()
        self.owner_label = "com.specpilot.acceptance.owner=" + self.project
        self.stack = self.private_root / "stack"
        self.compose_started = False
        self.compose_ids = {}
        self.report.update(validator="linux-service-tls-monitoring-cpu-acceptance",
            source="synthetic_http_and_actual_linux_compose", tls_execution_verified=False,
            prometheus_execution_verified=False, grafana_execution_verified=False,
            two_hour_soak_completed=False, public_deployment_verified=False,
            alert_notification_delivery_verified=False,
            protocol={"cycles_planned": cycles, "cycles_completed": 0})

    def docker(self, *arguments, **kwargs):
        if not arguments or arguments[0] != "run" or "--detach" in arguments or "-d" in arguments:
            return super().docker(*arguments, **kwargs)
        # --rm alone cannot clean up a container when subprocess.run kills the
        # Docker client on timeout. Own every inherited probe/keygen and promtool.
        name = self.project + "-oneoff-" + uuid.uuid4().hex[:12]
        self.one_offs.add(name)
        try:
            return super().docker("run", "--name", name, "--label", self.owner_label,
                                  *arguments[1:], **kwargs)
        finally:
            try:
                super().docker("rm", "--force", name, required=False, timeout=15)
            except (OSError, subprocess.SubprocessError, CommandFailure):
                check(self.report, "one_off_immediate_removal_completed", False)

    def compose(self, *arguments, **kwargs):
        return self.docker("compose", "--project-name", self.project, "--file",
                           str(self.stack / "compose.json"), *arguments, **kwargs)

    def private_file(self, path, data):
        with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as stream:
            stream.write(data)

    def images_and_certificates(self):
        self.stage_start("official-images-and-ephemeral-tls")
        self.require("docker_compose_available", self.docker("compose", "version", required=False).returncode == 0)
        self.images = {"service": self.image_id}
        identities = {}
        for role, tag in MONITOR_IMAGES.items():
            self.docker("pull", tag, timeout=300)
            info = json.loads(self.docker("image", "inspect", tag).stdout)[0]
            repository = tag.rsplit(":", 1)[0]
            allowed = {repository, "docker.io/" + repository}
            if "/" not in repository:
                allowed.add("docker.io/library/" + repository)
            refs = [ref for ref in info.get("RepoDigests", [])
                    if ref.split("@", 1)[0] in allowed and re.fullmatch(r"[^@]+@sha256:[0-9a-f]{64}", ref)]
            self.require(role + "_has_observed_registry_digest", bool(refs))
            self.images[role] = refs[0]
            identities[role] = {"requested_tag": tag, "resolved_digest": refs[0], "image_id": info["Id"],
                "os": info["Os"], "architecture": info["Architecture"],
                "release_selection_date": "2026-12-07", "release_source": RELEASE_SOURCES[role]}
        write_json(self.output / "stack-image-identities.json", identities)
        tls = self.private_root / "tls-input"
        tls.mkdir(mode=0o700)
        self.require("openssl_available", shutil.which("openssl") is not None)
        for name in ("ca", "wrong-ca"):
            command(["openssl", "req", "-new", "-x509", "-newkey", "rsa:2048", "-nodes",
                "-keyout", str(tls / (name + ".key")), "-out", str(tls / (name + ".crt")),
                "-days", "1", "-sha256", "-subj", "/CN=SpecPilot fixture " + name,
                "-addext", "basicConstraints=critical,CA:TRUE"], timeout=30)
        command(["openssl", "req", "-new", "-newkey", "rsa:2048", "-nodes",
            "-keyout", str(tls / "server.key"), "-out", str(tls / "server.csr"),
            "-subj", "/CN=localhost"], timeout=30)
        self.private_file(tls / "extensions.cnf", b"basicConstraints=critical,CA:FALSE\n"
            b"keyUsage=critical,digitalSignature,keyEncipherment\nextendedKeyUsage=serverAuth\n"
            b"subjectAltName=DNS:localhost,IP:127.0.0.1\n")
        command(["openssl", "x509", "-req", "-in", str(tls / "server.csr"),
            "-CA", str(tls / "ca.crt"), "-CAkey", str(tls / "ca.key"), "-CAcreateserial",
            "-out", str(tls / "server.crt"), "-days", "1", "-sha256",
            "-extfile", str(tls / "extensions.cnf")], timeout=30)
        for path in tls.iterdir():
            path.chmod(0o600)
            if path.suffix == ".key":
                self.canaries.extend(line for line in path.read_text().splitlines() if not line.startswith("-----"))
        self.tls = tls
        self.context = ssl.create_default_context(cafile=str(tls / "ca.crt"))
        self.require("tls_client_verifies_chain_and_hostname", self.context.check_hostname is True
                     and self.context.verify_mode == ssl.CERT_REQUIRED)

    def prepare(self, upstream):
        from specpilot.service_stack import prepare_stack
        self.credentials(upstream)
        admin_file = self.keys_dir / "stack-admin.json"
        self.private_file(admin_file, json.dumps({"token": self.keys["admin"],
            "token_sha256": digest(self.keys["admin"].encode())}).encode())
        self.grafana_password = secrets.token_urlsafe(36)
        self.grafana_auth = "Basic " + base64.b64encode(("admin:" + self.grafana_password).encode()).decode()
        self.canaries.extend((self.grafana_password, self.grafana_auth, self.grafana_auth[6:]))
        password_file = self.keys_dir / "grafana-password"
        self.private_file(password_file, self.grafana_password.encode())
        result = prepare_stack(self.config_dir / "service.json", self.stack,
            tls_cert=self.tls / "server.crt", tls_key=self.tls / "server.key",
            admin_key_file=admin_file, grafana_password_file=password_file,
            images=self.images, https_host="127.0.0.1", https_port=HTTPS_PORT,
            prometheus_port=PROMETHEUS_PORT, grafana_port=GRAFANA_PORT, uid=self.uid, gid=self.gid)
        self.require("stack_bundle_prepared", result.get("passed") is True)
        self.state = self.stack / "state/gateway"
        for relative in PUBLIC_CONFIGS:
            source = self.stack / relative
            target = self.output / "public-configuration" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        # Record validator/configuration inputs as well as the image build context.
        inputs = [Path(__file__).resolve(), ROOT / ".github/workflows/service-stack.yml",
                  ROOT / "tests/test_service_monitoring.py"]
        write_json(self.output / "integration-source-context.json", {"files": [file_record(p, ROOT) for p in inputs]})
        self.stage_start("actual-promtool-rule-and-configuration-validation")
        fixture = runpy.run_path(str(inputs[-1]))["promtool_rule_fixture"]()
        fixture_path = self.stack / "monitoring/prometheus/rule-tests.yml"
        self.private_file(fixture_path, json.dumps(fixture).encode())
        if os.getuid() == 0:
            os.chown(fixture_path, self.uid, self.gid)
        shutil.copyfile(fixture_path, self.output / "public-configuration/monitoring/prometheus/rule-tests.yml")
        self.report["promtool_rule_fixture_cases"] = len(fixture["tests"])
        for arguments in (("check", "config", "/etc/specpilot-monitoring/prometheus/prometheus.yml"),
                          ("test", "rules", "/etc/specpilot-monitoring/prometheus/rule-tests.yml")):
            try:
                checked = self.docker("run", "--rm", "--network", "none", *self.baseline_flags(),
                    "--mount", f"type=bind,source={self.stack / 'monitoring'},target=/etc/specpilot-monitoring,readonly",
                    "--mount", f"type=bind,source={self.stack / 'secrets/prometheus-admin-token'},target=/run/secrets/service-admin-token,readonly",
                    "--entrypoint", "/bin/promtool", self.images["prometheus"], *arguments,
                    timeout=30, required=False)
            except subprocess.TimeoutExpired as exc:
                self.promtool_output(arguments, exc.stdout or b"", exc.stderr or b"", None)
                raise
            self.promtool_output(arguments, checked.stdout, checked.stderr, checked.returncode)
            self.require("actual_promtool_" + arguments[0] + "_passed", checked.returncode == 0)

    def promtool_output(self, arguments, stdout, stderr, exit_code):
        excerpts = {"stdout": diagnostic_excerpt(stdout, self.canaries),
                    "stderr": diagnostic_excerpt(stderr, self.canaries)}
        leaked = any(value["canary_present"] for value in excerpts.values())
        record = {"command": list(arguments), "exit_code": exit_code,
            "stdout_bytes": len(stdout), "stdout_sha256": digest(stdout),
            "stderr_bytes": len(stderr), "stderr_sha256": digest(stderr)}
        if exit_code != 0 or leaked:
            record["diagnostics_file"] = "promtool-" + arguments[0] + "-diagnostics.json"
            write_json(self.output / record["diagnostics_file"], excerpts)
        self.report.setdefault("promtool", []).append(record)
        check(self.report, "promtool_output_has_no_credentials_or_body_canaries", not leaked)

    def request(self, port, path, *, context=None, authorization=None, method="GET", body=None):
        connection = (http.client.HTTPSConnection("127.0.0.1", port, context=context, timeout=3)
                      if context else http.client.HTTPConnection("127.0.0.1", port, timeout=3))
        try:
            headers = {"Connection": "close"}
            if authorization:
                headers["Authorization"] = authorization
            if body is not None:
                headers["Content-Type"] = "application/json"
                body = json.dumps(body, allow_nan=False).encode()
            connection.request(method, path, body=body, headers=headers)
            response = connection.getresponse()
            raw = response.read(1024 * 1024 + 1)
            if len(raw) > 1024 * 1024:
                raise ValueError("Fixture response exceeded the evidence budget")
            return response.status, raw, dict(response.getheaders())
        finally:
            connection.close()

    def json_api(self, port, path, *, auth=None, method="GET", body=None):
        status, raw, _ = self.request(port, path, authorization=auth, method=method, body=body)
        return status, json.loads(raw)

    def poll_api(self, port, path, predicate, *, auth=None, timeout=45):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                status, value = self.json_api(port, path, auth=auth)
                if status == 200 and predicate(value):
                    return value
            except (OSError, http.client.HTTPException, ValueError):
                pass
            time.sleep(.2)
        raise TimeoutError("Monitoring API condition was not observed")

    def open_tls(self, mode="success", role="tenant", **options):
        client = TLSClient(self.context, mode, token=self.keys[role] if role else None, **options)
        self.clients.append(client)
        return client

    def wire_tls(self, client, name, *, status=200, done=True, error=False):
        actual, raw = client.read()
        self.require(name, actual == status and (b"data: [DONE]" in raw) == done
                     and (b'"error"' in raw) == error and PRIVATE_ERROR.encode() not in raw
                     and (status != 200 or FRAGMENTS[0].encode() in raw)
                     and (not done or all(fragment.encode() in raw for fragment in FRAGMENTS)))
        self.report.setdefault("wire", []).append({"case": name, "status": actual,
            "bytes": len(raw), "sha256": digest(raw), "done_present": b"data: [DONE]" in raw})
        client.close()

    def runtime(self):
        self.stage_start("actual-compose-processes-and-tls-boundary")
        self.compose_started = True  # Also remove partial starts if Compose fails.
        self.compose("up", "--detach", "--no-build", "--pull", "never", timeout=120)
        identities = {}
        for role in ("gateway", "proxy", "prometheus", "grafana"):
            name = self.compose("ps", "--all", "--quiet", role).stdout.decode().strip()
            self.require(role + "_has_one_owned_container", bool(re.fullmatch(r"[0-9a-f]{64}", name)))
            self.compose_ids[role] = name
            info = self.inspect(name)
            host = info["HostConfig"]
            image_role = "service" if role == "gateway" else role
            self.require(role + "_actual_hardened_container", info["State"]["Running"] is True
                and info["State"]["Pid"] > 0 and info["Config"]["User"] == f"{self.uid}:{self.gid}"
                and host["ReadonlyRootfs"] is True and host["NetworkMode"] == "host"
                and "ALL" in host["CapDrop"] and any("no-new-privileges" in option for option in host["SecurityOpt"]))
            image_id = json.loads(self.docker("image", "inspect", self.images[image_role]).stdout)[0]["Id"]
            self.require(role + "_runs_resolved_image_without_shell", info["Image"] == image_id
                         and Path(info["Path"]).name in {"python", "nginx", "prometheus", "grafana"})
            identities[role] = {"image_id": info["Image"], "pid": info["State"]["Pid"],
                "user": info["Config"]["User"], "executable": info["Path"],
                "readonly_rootfs": host["ReadonlyRootfs"], "cap_drop": host["CapDrop"],
                "security_options": host["SecurityOpt"], "network_mode": host["NetworkMode"]}
        write_json(self.output / "stack-runtime.json", identities)
        self.ready(self.compose_ids["gateway"])
        probe = "import json,os,pathlib; s=dict(x.split(':',1) for x in pathlib.Path('/proc/1/status').read_text().splitlines() if ':' in x); print(json.dumps({'uid':os.getuid(),'readonly':bool(os.statvfs('/').f_flag & os.ST_RDONLY),'caps':int(s['CapEff'],16),'no_new_privs':int(s['NoNewPrivs'])}))"
        actual = json.loads(self.docker("exec", self.compose_ids["gateway"], "python", "-c", probe).stdout)
        self.require("actual_gateway_process_security", actual == {"uid": self.uid, "readonly": True, "caps": 0, "no_new_privs": 1})
        def tls_ready():
            try:
                return self.request(HTTPS_PORT, "/readyz", context=self.context)[0] == 200
            except (OSError, http.client.HTTPException):
                return False
        wait_for(tls_ready, timeout=10, label="verified HTTPS readiness")
        self.report["tls_execution_verified"] = True
        for label, context, hostname in (("wrong_ca", ssl.create_default_context(cafile=str(self.tls / "wrong-ca.crt")), "localhost"),
                                        ("wrong_hostname", self.context, "wrong-hostname.invalid")):
            rejected = False
            try:
                with socket.create_connection(("127.0.0.1", HTTPS_PORT), timeout=3) as transport:
                    with context.wrap_socket(transport, server_hostname=hostname):
                        pass
            except ssl.SSLCertVerificationError:
                rejected = True
            self.require("tls_" + label + "_rejected", rejected)
        with socket.create_connection(("127.0.0.1", HTTPS_PORT), timeout=3) as transport:
            with self.context.wrap_socket(transport, server_hostname="localhost") as secured:
                self.report["tls"] = {"version": secured.version(), "cipher": secured.cipher()[0],
                    "certificate_sha256": digest(secured.getpeercert(binary_form=True)),
                    "trusted_local_ca": True, "hostname_verified": True}

    def boundaries(self, upstream):
        self.stage_start("tls-roles-body-budgets-and-upload-deadline")
        for role, code in ((None, 401), ("unknown", 401), ("admin", 403)):
            self.wire_tls(self.open_tls(role=role), "tls_generation_role_" + str(role),
                          status=code, done=False, error=True)
        for path, role, code in (("/status", None, 404), ("/status", "tenant", 404),
                                 ("/metrics", None, 404), ("/metrics", "admin", 404),
                                 ("/v1/models", None, 404), ("/", None, 404)):
            status, raw, _ = self.request(HTTPS_PORT, path, context=self.context,
                authorization="Bearer " + self.keys[role] if role else None)
            self.require("tls_route_" + path + "_" + str(role), status == code)
        self.require("private_status_requires_authentication", self.get("/status")[0] == 401)
        status, raw, _ = self.get("/status", "tenant")
        value = json.loads(raw)
        self.require("private_tenant_status_is_scoped", status == 200 and value.get("tenant_id") == TENANT
            and not {"access", "tenant_counters", "run_id", "tenants"}.intersection(value)
            and "tenants" not in value["admission"])
        for role, code in ((None, 401), ("tenant", 403), ("admin", 200)):
            self.require("private_metrics_role_" + str(role), self.get("/metrics", role)[0] == code)
        plaintext_rejected = False
        try:
            plaintext_rejected = self.request(HTTPS_PORT, "/readyz")[0] != 200
        except (OSError, http.client.HTTPException):
            plaintext_rejected = True
        self.require("plaintext_does_not_reach_tls_application", plaintext_rejected)
        large = self.open_tls(raw=b"x" * 8193)
        status, raw = large.read()
        large.close()
        self.require("proxy_enforces_root_body_budget", status == 413 and b"data: [DONE]" not in raw)
        self.require("rejected_requests_never_reached_backend", not upstream.snapshot())
        started = time.monotonic()
        slow = self.open_tls(timeout_ms=1000, partial=True)
        status, raw = slow.read()
        elapsed = time.monotonic() - started
        slow.close()
        self.require("incomplete_upload_reaches_gateway_deadline", status == 504
            and json.loads(raw).get("error", {}).get("code") == "deadline_exceeded" and elapsed < 5)
        self.require("incomplete_upload_does_not_start_backend", not upstream.snapshot())
        self.status()
        self.report["upload_deadline"] = {"elapsed_s": elapsed, "complete_body_sent": False,
            "gateway_timeout_ms": 1000, "status": status,
            "tls_and_header_time_included_in_gateway_deadline": False}

    def protocol(self, upstream):
        self.stage_start("tls-streaming-and-repeated-fault-recovery")
        started = time.monotonic()
        for cycle in range(self.cycles):
            prefix = "cycle_" + str(cycle) + "_"
            client = self.open_tls("hold")
            first = client.first_event()
            self.require(prefix + "fragment_arrives_before_backend_release",
                FRAGMENTS[0].encode() in first and not upstream.release.is_set()
                and upstream.snapshot()[-1].get("finished") is False)
            upstream.release.set()
            self.wire_tls(client, prefix + "stream_completes_after_release")
            wait_for(lambda: upstream.snapshot()[-1]["finished"], label="released fixture finished")
            upstream.release.clear()
            self.status()
            self.wire_tls(self.open_tls("malformed"), prefix + "malformed_partial_has_no_done", done=False, error=True)
            self.status()
            client = self.open_tls("hold", timeout_ms=1000)
            self.require(prefix + "timeout_received_partial", FRAGMENTS[0].encode() in client.first_event())
            self.wire_tls(client, prefix + "deadline_ends_partial_stream", done=False, error=True)
            wait_for(lambda: upstream.snapshot()[-1]["disconnected"], label="timed-out backend socket closed")
            self.status()
            client = self.open_tls("hold")
            self.require(prefix + "disconnect_received_partial", FRAGMENTS[0].encode() in client.first_event())
            client.close()
            wait_for(lambda: upstream.snapshot()[-1]["disconnected"], label="client disconnect closes backend")
            state = self.status()
            self.require(prefix + "all_capacity_recovered", state["admission"]["live_tickets"] == 0
                and all(tenant["live_tickets"] == 0 for tenant in state["admission"]["tenants"].values()))
            self.wire_tls(self.open_tls(), prefix + "generation_recovers")
            self.status()
            self.clients.clear()
            self.report["protocol"]["cycles_completed"] += 1
        self.report["protocol"]["measured_elapsed_s"] = time.monotonic() - started
        self.require("one_backend_attempt_per_admitted_generation", len(upstream.snapshot()) == self.cycles * 5
            and all(row["valid"] and not row.get("fixture_wait_expired") for row in upstream.snapshot()))

    def monitoring(self, *, completed=None):
        if completed is None:
            completed = 2 * self.cycles
        if type(completed) is not int or completed < 0:
            raise ValueError("Expected completed count must be a nonnegative integer")
        self.stage_start("actual-authenticated-prometheus-and-grafana")
        def healthy(value):
            rows = value.get("data", {}).get("activeTargets", [])
            return value.get("status") == "success" and len(rows) == 1 and rows[0].get("health") == "up" and rows[0].get("lastError") == "" and rows[0].get("labels", {}).get("job") == JOB
        targets = self.poll_api(PROMETHEUS_PORT, "/api/v1/targets", healthy)
        row = targets["data"]["activeTargets"][0]
        self.require("real_prometheus_scraped_authenticated_private_metrics",
                     row["scrapeUrl"] == f"http://127.0.0.1:{PORT}/metrics")
        self.report["prometheus_target"] = {key: row[key] for key in ("labels", "health", "scrapeUrl", "lastScrape")}
        query = "specpilot_service_requests_completed_total{job=\"" + JOB + "\"}"
        path = "/api/v1/query?" + urlencode({"query": query})
        result = self.poll_api(PROMETHEUS_PORT, path, lambda value: vector_value(value, labels={"job": JOB}) == completed)
        status, raw, _ = self.get("/metrics", "admin")
        self.require("real_prometheus_query_matches_gateway_counter", status == 200
                     and sample(parse_metrics(raw), "requests_completed_total") == completed)
        (self.output / "metrics.prom").write_bytes(raw)
        write_json(self.output / "prometheus-query.json", result)
        self.report["prometheus_execution_verified"] = True
        health = self.poll_api(GRAFANA_PORT, "/api/health", lambda value: value.get("database") == "ok", timeout=60)
        dashboard_path = "/api/dashboards/uid/" + DASHBOARD_UID
        code, _ = self.json_api(GRAFANA_PORT, dashboard_path)
        self.require("grafana_dashboard_requires_authentication", code == 401)
        dashboard = self.poll_api(GRAFANA_PORT, dashboard_path,
            lambda value: value.get("dashboard", {}).get("uid") == DASHBOARD_UID,
            auth=self.grafana_auth, timeout=30)
        self.require("grafana_dashboard_was_provisioned", dashboard.get("meta", {}).get("provisioned") is True)
        panels = dashboard["dashboard"].get("panels", [])
        expected = json.loads((self.stack / "monitoring/grafana/dashboards/specpilot.json").read_text())["panels"]
        self.require("grafana_has_fourteen_expected_panels", len(panels) == 14
            and [(p.get("id"), p.get("title"), p.get("type")) for p in panels]
            == [(p["id"], p["title"], p["type"]) for p in expected])
        code, datasource = self.json_api(GRAFANA_PORT, "/api/datasources/uid/" + DATASOURCE_UID, auth=self.grafana_auth)
        self.require("grafana_datasource_was_provisioned", code == 200 and datasource.get("uid") == DATASOURCE_UID
            and datasource.get("type") == "prometheus" and datasource.get("access") == "proxy"
            and datasource.get("url") == f"http://127.0.0.1:{PROMETHEUS_PORT}")
        code, result = self.json_api(GRAFANA_PORT, "/api/datasources/proxy/uid/" + DATASOURCE_UID + path,
                                     auth=self.grafana_auth)
        self.require("grafana_proxy_queries_real_prometheus", code == 200
                     and vector_value(result, labels={"job": JOB}) == completed)
        code, backend = self.json_api(GRAFANA_PORT, "/api/ds/query", auth=self.grafana_auth, method="POST",
            body={"queries": [{"refId": "A", "datasource": {"uid": DATASOURCE_UID, "type": "prometheus"},
                    "expr": query, "instant": True, "range": False, "format": "time_series",
                    "intervalMs": 5000, "maxDataPoints": 1}], "from": "now-5m", "to": "now"})
        backend_sample = grafana_value(backend) if code == 200 else None
        self.require("grafana_prometheus_backend_plugin_returns_observed_counter",
                     code == 200 and backend_sample == completed)
        write_json(self.output / "grafana-observed.json", {"version": health.get("version"),
            "dashboard_uid": DASHBOARD_UID, "provisioned": True,
            "panel_count": len(panels),
            "datasource": {key: datasource.get(key) for key in ("uid", "name", "type", "access", "url")},
            "proxy_query": result, "backend_query": {"endpoint": "/api/ds/query", "status": code,
                "datasource_uid": DATASOURCE_UID, "expression": query, "ref_id": "A",
                "frame_count": 1, "numeric_sample": backend_sample}})
        self.report["grafana_execution_verified"] = True

    def audit_run(self, run, label, *, requests, attempts, outcomes):
        final = json.loads((run / "run.json").read_text())
        self.require(label + "_closed_capture", final.get("status") == "closed" and final.get("failure") is None
            and all(final.get(key) is True for key in ("passed", "capture_complete", "cleanup_complete")))
        observations = run / "observations"
        replay = replay_observations(observations, timeout_s=10)
        counts = replay["counts"]
        self.require(label + "_complete_replay", all(replay.get(key) is True for key in ("valid", "passed", "capture_complete"))
            and counts["requests_registered"] == counts["requests_finished"] == requests
            and counts["attempts_started"] == counts["attempts_finished"] == attempts
            and counts["requests_incomplete"] == counts["attempts_incomplete"] == 0)
        events = [json.loads(line) for line in (observations / "events.jsonl").read_bytes().splitlines()]
        actual = Counter(event["data"]["outcome"] for event in events if event["kind"] == "request_finished")
        self.require(label + "_terminal_outcomes_match_protocol", dict(actual) == outcomes)
        retained = self.output / label
        retained.mkdir()
        write_json(retained / "run-summary.json", {key: final[key] for key in (
            "schema_version", "status", "run_id", "specpilot_version", "admission", "counters",
            "failure", "cleanup_complete", "capture_complete", "passed")})
        write_json(retained / "replayed.json", replay)
        for filename in ("events.jsonl", "journal.json"):
            destination = retained / "observations" / filename
            destination.parent.mkdir(exist_ok=True)
            shutil.copyfile(observations / filename, destination)
        logs = sorted((run / "operational").glob("events.jsonl*"))
        self.require(label + "_logs_bounded_and_closed", 0 < len(logs) <= LOG_BACKUPS + 1
            and all(path.stat().st_size <= LOG_MAX_BYTES for path in logs)
            and final["operational_log"].get("passed") is True)
        for path in logs:
            destination = retained / "operational" / path.name
            destination.parent.mkdir(exist_ok=True)
            shutil.copyfile(path, destination)

    def alert_and_restart(self, upstream):
        self.stage_start("real-alert-fires-and-resolves-on-service-restart")
        first = self.run_directories()[0]
        self.stop(self.compose_ids["gateway"], "first-run")
        self.audit_run(first, "first-run", requests=5 * self.cycles + 1, attempts=5 * self.cycles,
            outcomes={"completed": 2 * self.cycles, "protocol_error": self.cycles,
                      "timeout": self.cycles + 1, "cancelled": self.cycles})
        previous = len(upstream.snapshot())
        client = self.open_tls()
        code, raw = client.read()
        client.close()
        self.require("proxy_connect_failure_has_no_backend_attempt", code == 502
            and b"data: [DONE]" not in raw and len(upstream.snapshot()) == previous)
        def firing(value):
            return any(row.get("labels", {}).get("alertname") == ALERT and row.get("state") == "firing"
                       for row in value.get("data", {}).get("alerts", []))
        started = time.monotonic()
        observed = self.poll_api(PROMETHEUS_PORT, "/api/v1/alerts", firing, timeout=45)
        self.report["alert"] = {"name": ALERT, "firing_observed": True,
            "firing_observation_elapsed_s": time.monotonic() - started,
            "states": [{"name": row["labels"]["alertname"], "state": row["state"]}
                       for row in observed["data"]["alerts"]]}
        self.docker("start", self.compose_ids["gateway"])
        self.ready(self.compose_ids["gateway"])
        started = time.monotonic()
        self.poll_api(PROMETHEUS_PORT, "/api/v1/query?" + urlencode({"query": 'up{job="' + JOB + '"}'}),
                      lambda value: vector_value(value, labels={"job": JOB}) == 1, timeout=20)
        self.poll_api(PROMETHEUS_PORT, "/api/v1/alerts", lambda value: value.get("status") == "success" and not any(
            row.get("labels", {}).get("alertname") == ALERT for row in value.get("data", {}).get("alerts", [])), timeout=20)
        self.report["alert"].update(resolution_observed=True, resolution_observation_elapsed_s=time.monotonic() - started)
        self.require("real_alert_fired_and_resolved", True)
        self.wire_tls(self.open_tls(), "tls_generation_after_restart")
        self.status()
        second = next(path for path in self.run_directories() if path != first)
        self.stop(self.compose_ids["gateway"], "second-run")
        self.audit_run(second, "second-run", requests=1, attempts=1, outcomes={"completed": 1})

    def exercise(self):
        self.source_and_build()
        self.report["source_context"]["artifact_name"] = os.environ.get("SPECPILOT_STACK_ARTIFACT")
        for port in (PORT, HTTPS_PORT, PROMETHEUS_PORT, GRAFANA_PORT):
            with socket.socket() as reservation:
                reservation.bind(("127.0.0.1", port))
        self.images_and_certificates()
        with tenant_upstream() as upstream:
            self.prepare(upstream)
            self.runtime()
            self.require("stack_readiness_does_not_contact_backend", not upstream.snapshot())
            self.boundaries(upstream)
            self.protocol(upstream)
            self.monitoring()
            self.alert_and_restart(upstream)
            self.require("credentials_and_tenant_selectors_not_forwarded", all(not any(row.values()) for row in upstream.header_records))
            self.report["upstream"] = {"requests": upstream.snapshot(), "header_checks": upstream.header_records}

    def cleanup(self):
        for client in self.clients:
            client.close()
        try:
            if self.compose_started and shutil.which("docker"):
                try:
                    logs = self.compose("logs", "--no-color", "--no-log-prefix", required=False)
                    check(self.report, "compose_output_retrieved_for_privacy_scan", logs.returncode == 0)
                    leaked = any(secret.encode() in logs.stdout + logs.stderr for secret in self.canaries)
                    check(self.report, "compose_output_has_no_credentials_or_body_canaries", not leaked)
                    self.report["compose_output"] = {"stdout_bytes": len(logs.stdout), "stdout_sha256": digest(logs.stdout),
                        "stderr_bytes": len(logs.stderr), "stderr_sha256": digest(logs.stderr), "canary_present": leaked}
                except (OSError, subprocess.SubprocessError):
                    check(self.report, "compose_output_retrieved_for_privacy_scan", False)
                # Teardown is independent of log retrieval, even after a partial up.
                try:
                    result = self.compose("down", "--volumes", "--remove-orphans", "--timeout", "8", required=False, timeout=45)
                    check(self.report, "owned_compose_project_removed", result.returncode == 0)
                except (OSError, subprocess.SubprocessError):
                    check(self.report, "owned_compose_project_removed", False)
                try:
                    remaining = self.docker("ps", "--all", "--quiet", "--filter",
                        "label=com.docker.compose.project=" + self.project).stdout.decode().split()
                    for container in remaining:
                        self.docker("rm", "--force", container)
                    check(self.report, "owned_compose_containers_absent", not self.docker("ps", "--all", "--quiet", "--filter",
                        "label=com.docker.compose.project=" + self.project).stdout.strip())
                except (OSError, subprocess.SubprocessError, CommandFailure):
                    check(self.report, "owned_compose_containers_absent", False)
        finally:
            try:
                self.cleanup_one_offs()
            finally:
                self.private.cleanup()
                check(self.report, "ephemeral_private_inputs_removed", not self.private_root.exists())

    def cleanup_one_offs(self):
        if not self.one_offs:
            return
        # This runs even if an image probe/keygen/promtool failed before Compose.
        # Retry known names, then sweep only this validator's unguessable label.
        if shutil.which("docker") is None:
            check(self.report, "owned_one_off_containers_absent", False)
            return
        for name in sorted(self.one_offs):
            try:
                self.docker("rm", "--force", name, required=False, timeout=15)
            except (OSError, subprocess.SubprocessError, CommandFailure):
                pass
        try:
            remaining = self.docker("ps", "--all", "--quiet", "--filter", "label=" + self.owner_label).stdout.decode().split()
            for container in remaining:
                self.docker("rm", "--force", container, timeout=15)
            absent = not self.docker("ps", "--all", "--quiet", "--filter", "label=" + self.owner_label).stdout.strip()
            check(self.report, "owned_one_off_containers_absent", absent)
            self.report["one_off_cleanup"] = {"owned_runs": len(self.one_offs), "remaining_containers": 0 if absent else None}
        except (OSError, subprocess.SubprocessError, CommandFailure):
            check(self.report, "owned_one_off_containers_absent", False)

    def finish(self):
        protect_artifacts(self.report, self.output, self.canaries)
        self.report["finished_at_utc"] = now()
        self.report["checks_run"] = len(self.report["checks"])
        self.report["checks_passed"] = sum(row["passed"] for row in self.report["checks"])
        self.report["passed"] = bool(self.report["checks"]) and all(row["passed"] for row in self.report["checks"]) and "failure" not in self.report
        self.report["safe_to_upload"] = True
        write_json(self.output / SUMMARY, self.report)
        if any(secret.encode() in path.read_bytes() for path in self.output.rglob("*")
               if path.is_file() for secret in self.canaries):
            raise RuntimeError("Final artifact privacy check failed")
        seal_artifacts(self.output)
        verify_artifacts(self.output)
        print("service stack: " + ("passed" if self.report["passed"] else "failed"), flush=True)
        return 0 if self.report["passed"] else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--output-dir", help="New directory for sanitized integration evidence")
    action.add_argument("--verify-artifacts", help="Check the completed scan and sealed artifact hashes")
    parser.add_argument("--image", default="specpilot-service:dev10-stack-acceptance")
    parser.add_argument("--fault-cycles", type=int, default=3, help="Bounded functional fault cycles (1..12); not a soak")
    args = parser.parse_args(argv)
    if args.verify_artifacts:
        try:
            verify_artifacts(args.verify_artifacts)
        except (OSError, ValueError, TypeError, KeyError):
            print("Artifact upload blocked: scan missing, incomplete, or changed.", file=sys.stderr)
            return 1
        print("Sanitized stack artifact manifest verified.")
        return 0
    if not 1 <= args.fault_cycles <= 12:
        parser.error("--fault-cycles must be in [1, 12]")
    if re.fullmatch(r"[a-z0-9][a-z0-9._/-]*(?::[A-Za-z0-9][A-Za-z0-9._-]{0,127})?", args.image) is None:
        parser.error("--image must be a local Docker image tag")
    output = Path(args.output_dir).expanduser().resolve()
    try:
        output.mkdir(parents=True, exist_ok=False, mode=0o700)
    except OSError:
        parser.error("output directory must be new and writable")
    acceptance = StackAcceptance(output, args.image, args.fault_cycles)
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
