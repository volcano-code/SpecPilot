"""Prepare a private, immutable-image Linux TLS and monitoring deployment.

This module only writes a new bundle. It does not start Docker, attest an image,
validate a certificate's trust or hostname, or contact an upstream engine.
Every input is read once through a bounded, non-symlink regular-file descriptor;
the configuration and credentials validated are the bytes copied into the bundle.
"""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
import ctypes
import errno
import hashlib
import hmac
import ipaddress
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import secrets
import shutil
import ssl
import stat
import sys

from .phase1_http import _endpoint
from .rounds import strict_json_loads
from .service import ServiceConfig


GATEWAY_PORT = 18080
_IMAGE_KEYS = frozenset(("service", "proxy", "prometheus", "grafana"))
_DIGEST = re.compile(r"sha256:[0-9a-f]{64}\Z")
_REPOSITORY = re.compile(
    r"[a-z0-9]+(?:(?:[._]|__|-+)[a-z0-9]+)*(?::[0-9]{1,5})?"
    r"(?:/[a-z0-9]+(?:(?:[._]|__|-+)[a-z0-9]+)*)*"
    r"(?::[A-Za-z0-9_][A-Za-z0-9_.-]{0,127})?\Z")
_TOKEN = re.compile(r"[A-Za-z0-9_-]{43,128}\Z")
_CERTIFICATES = re.compile(
    rb"\s*(?:-----BEGIN CERTIFICATE-----\r?\n[A-Za-z0-9+/=\r\n]+"
    rb"-----END CERTIFICATE-----\s*)+\Z")
_MONITORING_FILES = frozenset((
    "prometheus/prometheus.yml", "prometheus/rules.yml", "grafana/grafana.ini",
    "grafana/provisioning/datasources/specpilot.yml",
    "grafana/provisioning/dashboards/specpilot.yml", "grafana/dashboards/specpilot.json",
))


def _path(value):
    try:
        path = Path(value).expanduser().absolute()
        if ".." in path.parts or not path.name or "\x00" in os.fspath(path):
            raise ValueError
        return path
    except (TypeError, ValueError, RuntimeError):
        raise ValueError("Stack paths must be explicit filesystem paths without parent traversal") from None


@contextmanager
def _directory(path):
    """Walk from / using directory descriptors, rejecting symlink ancestors."""
    descriptor = os.open("/", os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        for part in path.parts[1:]:
            next_fd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
                              dir_fd=descriptor)
            os.close(descriptor)
            descriptor = next_fd
        yield descriptor
    finally:
        os.close(descriptor)


def _read_input(path, limit, label):
    """O_NONBLOCK prevents a FIFO from blocking before fstat can reject it."""
    try:
        with _directory(path.parent) as parent:
            descriptor = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC,
                                 dir_fd=parent)
        try:
            before = os.fstat(descriptor)
            if not stat.S_ISREG(before.st_mode) or not 0 < before.st_size <= limit:
                raise ValueError
            with os.fdopen(descriptor, "rb", closefd=False) as stream:
                data = stream.read(limit + 1)
            after = os.fstat(descriptor)
            if (len(data) > limit or len(data) != before.st_size
                    or (before.st_size, before.st_mtime_ns, before.st_ctime_ns)
                    != (after.st_size, after.st_mtime_ns, after.st_ctime_ns)):
                raise ValueError
            return data
        finally:
            os.close(descriptor)
    except (OSError, ValueError):
        raise ValueError(f"{label} must be a bounded, stable regular file without symlinks") from None


def _config(raw):
    try:
        config = ServiceConfig.from_dict(strict_json_loads(raw.decode("utf-8")))
    except (TypeError, ValueError, UnicodeError, RecursionError):
        raise ValueError("Stack service configuration must be valid strict UTF-8 JSON") from None
    if config.access is None or config.access.mode != "bearer":
        raise ValueError("Stack deployment requires bearer authentication")
    if config.operational_log is None:
        raise ValueError("Stack deployment requires bounded operational logging")
    return config


def _admin_token(raw, config):
    try:
        value = strict_json_loads(raw.decode("ascii"))
        if (type(value) is not dict or set(value) != {"token", "token_sha256"}
                or type(value["token"]) is not str or _TOKEN.fullmatch(value["token"]) is None
                or type(value["token_sha256"]) is not str):
            raise ValueError
        token = value["token"].encode("ascii")
        digest = hashlib.sha256(token).hexdigest()
        if (not hmac.compare_digest(value["token_sha256"], digest)
                or not any(hmac.compare_digest(digest, verifier)
                           for verifier in config.access.admin_token_sha256)):
            raise ValueError
        return token + b"\n"
    except (TypeError, ValueError, UnicodeError, RecursionError):
        raise ValueError("Prometheus requires a valid keygen JSON file for a configured admin key") from None


def _grafana_password(raw):
    # A single optional final newline is a file convention, not part of the
    # password. Grafana's file provider trims surrounding whitespace itself.
    password = raw[:-1] if raw.endswith(b"\n") else raw
    if (not 16 <= len(password) <= 256 or password.strip() != password
            or any(character < 33 or character > 126 for character in password)):
        raise ValueError("Grafana password must contain 16 to 256 printable ASCII characters without whitespace")
    return password + b"\n"


def _images(images):
    if not isinstance(images, Mapping) or set(images) != _IMAGE_KEYS:
        raise ValueError("Stack images must specify service, proxy, prometheus and grafana")
    result = {}
    for name in sorted(_IMAGE_KEYS):
        value = images[name]
        if type(value) is not str or len(value) > 512:
            raise ValueError("Stack images must be immutable SHA-256 image identities")
        if _DIGEST.fullmatch(value) is None:
            repository, separator, digest = value.partition("@")
            if (separator != "@" or _REPOSITORY.fullmatch(repository) is None
                    or _DIGEST.fullmatch(digest) is None):
                raise ValueError("Stack images must be immutable SHA-256 image identities")
        result[name] = value
    return result


def _identity(uid, gid):
    uid = os.getuid() if uid is None else uid
    gid = os.getgid() if gid is None else gid
    if any(type(value) is not int or not 1 <= value <= 2147483647 for value in (uid, gid)):
        raise ValueError("Stack containers require nonroot uid and gid; root must select both explicitly")
    if os.geteuid() != 0 and (uid != os.getuid() or gid != os.getgid()):
        raise ValueError("Unprivileged stack preparation must use the current uid and gid")
    return uid, gid


def _listeners(config, https_host, https_port, prometheus_port, grafana_port):
    try:
        if type(https_host) is not str or "%" in https_host:
            raise ValueError
        address = ipaddress.ip_address(https_host)
    except ValueError:
        raise ValueError("HTTPS listener must be an explicit IPv4 or IPv6 address") from None
    ports = {"gateway": GATEWAY_PORT, "https": https_port,
             "prometheus": prometheus_port, "grafana": grafana_port}
    if any(type(port) is not int or not 1024 <= port <= 65535 for port in ports.values()):
        raise ValueError("Stack listener ports must be integers from 1024 through 65535")
    if len(set(ports.values())) != len(ports):
        raise ValueError("Stack listener ports must be distinct")
    _, upstream_port = _endpoint(config.upstream_base_url, "/v1/chat/completions")
    if upstream_port in ports.values():
        raise ValueError("Engine upstream must use a port separate from every stack listener")
    return str(address), ports


def _nginx(config, host, port):
    listener = f"[{host}]:{port}" if ":" in host else f"{host}:{port}"
    timeout = math.ceil(config.request_timeout_s) + 10
    return f"""# Gateway deadline starts after TLS and request headers reach the gateway.
# Body/proxy/send timeouts are idle intervals, not an end-to-end deadline.
# HTTP client_header_timeout also bounds TLS initialization in nginx.
worker_processes 1;
worker_shutdown_timeout 5s;
pid /tmp/nginx.pid;
error_log /dev/null emerg;
events {{ worker_connections 1024; }}
http {{
    access_log off;
    server_tokens off;
    default_type application/octet-stream;
    client_header_timeout 10s;
    client_header_buffer_size 1k;
    large_client_header_buffers 4 8k;
    client_max_body_size {config.max_request_bytes};
    client_body_buffer_size 16k;
    client_body_timeout {timeout}s;
    client_body_in_file_only off;
    client_body_temp_path /tmp/client_body;
    proxy_temp_path /tmp/proxy;
    fastcgi_temp_path /tmp/fastcgi;
    uwsgi_temp_path /tmp/uwsgi;
    scgi_temp_path /tmp/scgi;
    keepalive_timeout 5s;
    keepalive_requests 100;
    send_timeout {timeout}s;
    reset_timedout_connection on;
    gzip off;
    proxy_http_version 1.1;
    proxy_request_buffering off;
    proxy_buffering off;
    proxy_cache off;
    proxy_max_temp_file_size 0;
    proxy_ignore_headers X-Accel-Buffering;
    proxy_ignore_client_abort off;
    proxy_next_upstream off;
    proxy_intercept_errors off;
    proxy_connect_timeout 5s;
    proxy_read_timeout {timeout}s;
    proxy_send_timeout {timeout}s;
    # Only supported application headers reach the gateway. Nginx supplies
    # Content-Length/Transfer-Encoding from its parsed request body framing.
    proxy_pass_request_headers off;
    proxy_set_header Host 127.0.0.1;
    proxy_set_header Connection "";
    proxy_set_header Authorization $http_authorization;
    proxy_set_header Content-Type $http_content_type;
    proxy_set_header Content-Encoding $http_content_encoding;
    proxy_set_header X-Specpilot-Timeout-Ms $http_x_specpilot_timeout_ms;
    server {{
        listen {listener} ssl;
        server_name _;
        ssl_certificate /etc/specpilot-tls/server.crt;
        ssl_certificate_key /etc/specpilot-tls/server.key;
        ssl_protocols TLSv1.2 TLSv1.3;
        ssl_session_cache shared:TLS:1m;
        ssl_session_timeout 10m;
        ssl_session_tickets off;
        ssl_buffer_size 4k;
        location = /v1/chat/completions {{
            if ($request_method != POST) {{ return 405; }}
            proxy_pass http://127.0.0.1:{GATEWAY_PORT};
        }}
        location = /healthz {{
            if ($request_method != GET) {{ return 405; }}
            proxy_pass http://127.0.0.1:{GATEWAY_PORT};
        }}
        location = /readyz {{
            if ($request_method != GET) {{ return 405; }}
            proxy_pass http://127.0.0.1:{GATEWAY_PORT};
        }}
        location / {{ return 404; }}
    }}
}}
"""


def _bind(source, target, *, writable=False):
    return {"type": "bind", "source": "./" + source, "target": target,
            "read_only": not writable, "bind": {"create_host_path": False}}


def _compose(config, images, ports, uid, gid):
    def service(image):
        return {"image": image, "pull_policy": "never" if image.startswith("sha256:") else "missing",
                "network_mode": "host", "user": f"{uid}:{gid}", "read_only": True,
                "cap_drop": ["ALL"], "security_opt": ["no-new-privileges:true"],
                "tmpfs": ["/tmp:rw,noexec,nosuid,nodev,size=64m,mode=1777"],
                "pids_limit": 256, "restart": "unless-stopped", "stop_grace_period": "15s",
                "logging": {"driver": "json-file", "options": {"max-size": "1m", "max-file": "3"}}}
    gateway = service(images["service"])
    # Uvicorn can wait one shutdown interval before lifespan shutdown; then
    # Gateway.close can wait separately for owners, their cancellation, and
    # backend-client closure. Leave another ten seconds for final audit writes.
    gateway.update(
        entrypoint=["python", "-m", "specpilot", "service", "managed"],
        command=["--config", "/config/service.json", "--state-dir", "/state", "--port", str(GATEWAY_PORT)],
        working_dir="/state", stop_grace_period=f"{4 * math.ceil(config.shutdown_timeout_s) + 10}s",
        volumes=[_bind("service.json", "/config/service.json"), _bind("state/gateway", "/state", writable=True)],
        healthcheck={"test": ["CMD", "python", "-c",
            "import urllib.request; r=urllib.request.urlopen('http://127.0.0.1:18080/readyz',timeout=1); assert r.status==200"],
            "interval": "5s", "timeout": "2s", "start_period": "5s", "retries": 3})
    proxy = service(images["proxy"])
    proxy.update(entrypoint=["nginx"],
        command=["-c", "/etc/specpilot/nginx.conf", "-g", "daemon off;", "-e", "/dev/null"],
        stop_signal="SIGQUIT", depends_on={"gateway": {"condition": "service_healthy"}},
        volumes=[_bind("nginx.conf", "/etc/specpilot/nginx.conf"),
                 _bind("tls", "/etc/specpilot-tls")])
    prometheus = service(images["prometheus"])
    prometheus.update(entrypoint=["/bin/prometheus"],
        command=["--config.file=/etc/specpilot-monitoring/prometheus/prometheus.yml",
                 f"--web.listen-address=127.0.0.1:{ports['prometheus']}",
                 "--storage.tsdb.path=/prometheus", "--storage.tsdb.retention.time=24h",
                 "--storage.tsdb.retention.size=256MB", "--query.timeout=30s", "--query.max-concurrency=8"],
        depends_on={"gateway": {"condition": "service_started"}},
        volumes=[_bind("monitoring", "/etc/specpilot-monitoring"),
                 _bind("secrets/prometheus-admin-token", "/run/secrets/service-admin-token"),
                 _bind("state/prometheus", "/prometheus", writable=True)])
    grafana = service(images["grafana"])
    grafana.update(entrypoint=["/usr/share/grafana/bin/grafana"],
        command=["server", "--homepath=/usr/share/grafana", "--config=/etc/specpilot-monitoring/grafana/grafana.ini"],
        working_dir="/usr/share/grafana", depends_on={"prometheus": {"condition": "service_started"}},
        # The official image sets GF_PATHS_* in ENV. Those settings override
        # grafana.ini even when its shell entrypoint is bypassed.
        environment={"GF_PATHS_CONFIG": "/etc/specpilot-monitoring/grafana/grafana.ini",
                     "GF_PATHS_DATA": "/var/lib/grafana", "GF_PATHS_LOGS": "/tmp/grafana-logs",
                     "GF_PATHS_PLUGINS": "/var/lib/grafana/plugins",
                     "GF_PATHS_PROVISIONING": "/etc/specpilot-monitoring/grafana/provisioning"},
        volumes=[_bind("monitoring", "/etc/specpilot-monitoring"),
                 _bind("secrets/grafana-admin-password", "/run/secrets/grafana-admin-password"),
                 _bind("state/grafana", "/var/lib/grafana", writable=True)])
    return {"services": {"gateway": gateway, "proxy": proxy, "prometheus": prometheus, "grafana": grafana}}


def _write(path, data):
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "wb", closefd=False) as stream:
            stream.write(data)
            stream.flush()
            os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _publish(parent, staged, name):
    """Linux RENAME_NOREPLACE never overwrites even a concurrently created empty directory."""
    library = ctypes.CDLL(None, use_errno=True)
    rename = getattr(library, "renameat2", None)
    if rename is None:
        raise RuntimeError("Stack preparation requires Linux renameat2 support")
    rename.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
    rename.restype = ctypes.c_int
    if rename(parent, os.fsencode(staged), parent, os.fsencode(name), 1) != 0:
        number = ctypes.get_errno()
        if number == errno.EEXIST:
            raise ValueError("Stack destination already exists")
        raise OSError(number, "Stack directory could not be published")


def _build(parent, name, files, uid, gid):
    staged = ".specpilot-stack-" + secrets.token_hex(12)
    os.mkdir(staged, mode=0o700, dir_fd=parent)
    os.chmod(staged, 0o700, dir_fd=parent, follow_symlinks=False)
    root = Path(f"/proc/self/fd/{parent}") / staged
    published = False
    try:
        directories = {PurePosixPath("state"), PurePosixPath("state/gateway"),
                       PurePosixPath("state/prometheus"), PurePosixPath("state/grafana")}
        for filename in files:
            directories.update(PurePosixPath(filename).parents)
        directories.discard(PurePosixPath("."))
        for directory in sorted(directories, key=lambda item: (len(item.parts), str(item))):
            (root / directory).mkdir(mode=0o700)
            (root / directory).chmod(0o700)
        for filename, data in files.items():
            _write(root / filename, data)
        try:
            context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            context.minimum_version = ssl.TLSVersion.TLSv1_2
            # Supplying a password callback prevents OpenSSL from prompting for
            # encrypted keys. Deployment requires a directly usable PEM key.
            context.load_cert_chain(root / "tls/server.crt", root / "tls/server.key", password=lambda: "")
        except (OSError, ValueError, ssl.SSLError):
            raise ValueError("TLS certificate and unencrypted private key must form a supported matching pair") from None
        if os.geteuid() == 0:
            for filename in files:
                os.chown(root / filename, uid, gid, follow_symlinks=False)
            for directory in sorted(directories, key=lambda item: -len(item.parts)):
                os.chown(root / directory, uid, gid, follow_symlinks=False)
            os.chown(root, uid, gid, follow_symlinks=False)
        _publish(parent, staged, name)
        published = True
    finally:
        if not published:
            shutil.rmtree(staged, dir_fd=parent)


def prepare_stack(config_path, output_dir, *, tls_cert, tls_key, admin_key_file,
                  grafana_password_file, images, https_host="127.0.0.1", https_port=18443,
                  prometheus_port=19090, grafana_port=13000, uid=None, gid=None):
    """Create one new private bundle and return only credential-free configuration facts.

    The output parent must already exist. Existing destinations, including empty
    directories and dangling symlinks, are never changed. Inputs may not contain
    symlink components. A root caller must explicitly choose a nonroot uid/gid;
    an ordinary caller uses its own identity and retains ownership of all files.

    ``admin_key_file`` is JSON produced by ``service keygen``. Its token must
    match a configured *admin* verifier; tenant keys are refused. The Grafana
    password file is raw printable ASCII, 16..256 bytes plus an optional newline.
    ``images`` has exactly service/proxy/prometheus/grafana keys, each an immutable
    repository@sha256 digest or a local sha256 image ID. No tags are resolved here.
    """
    if not sys.platform.startswith("linux"):
        raise ValueError("Stack preparation supports Linux host networking only")
    uid, gid = _identity(uid, gid)
    images = _images(images)
    destination = _path(output_dir)
    paths = {"config": _path(config_path), "certificate": _path(tls_cert), "key": _path(tls_key),
             "admin": _path(admin_key_file), "password": _path(grafana_password_file)}
    try:
        with _directory(destination.parent) as parent:
            try:
                os.stat(destination.name, dir_fd=parent, follow_symlinks=False)
            except FileNotFoundError:
                pass
            else:
                raise ValueError("Stack destination already exists")
            raw_config = _read_input(paths["config"], 262144, "Service configuration")
            config = _config(raw_config)
            host, ports = _listeners(config, https_host, https_port, prometheus_port, grafana_port)
            certificate = _read_input(paths["certificate"], 262144, "TLS certificate chain")
            if _CERTIFICATES.fullmatch(certificate) is None:
                raise ValueError("TLS certificate input must contain only PEM certificates")
            key = _read_input(paths["key"], 65536, "TLS private key")
            admin = _admin_token(_read_input(paths["admin"], 4096, "Admin key JSON"), config)
            password = _grafana_password(_read_input(paths["password"], 257, "Grafana password"))
            from .service_monitoring import monitoring_files
            monitoring = monitoring_files(gateway_port=GATEWAY_PORT,
                prometheus_port=ports["prometheus"], grafana_port=ports["grafana"])
            if (type(monitoring) is not dict or set(monitoring) != _MONITORING_FILES
                    or any(type(value) is not str or len(value.encode("utf-8")) > 1048576
                           for value in monitoring.values())):
                raise ValueError("Monitoring bundle must contain the supported bounded configuration files")
            files = {"service.json": raw_config, "tls/server.crt": certificate, "tls/server.key": key,
                     "secrets/prometheus-admin-token": admin, "secrets/grafana-admin-password": password,
                     "nginx.conf": _nginx(config, host, ports["https"]).encode("utf-8"),
                     "compose.json": (json.dumps(_compose(config, images, ports, uid, gid),
                         indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")}
            files.update({"monitoring/" + name: value.encode("utf-8") for name, value in monitoring.items()})
            _build(parent, destination.name, files, uid, gid)
    except OSError:
        raise ValueError("Stack bundle could not be prepared from the specified private paths") from None
    return {"schema_version": 1, "operation": "service_stack_prepare", "passed": True,
            "compose_file": "compose.json", "file_count": len(files), "service_count": 4,
            "directory_mode": "0700", "file_mode": "0600", "uid": uid, "gid": gid,
            "images": images, "https_host": host, "ports": ports,
            "tenant_count": len(config.access.tenants),
            "tenant_key_count": sum(len(tenant.token_sha256) for tenant in config.access.tenants),
            "admin_key_count": len(config.access.admin_token_sha256),
            "config_sha256": config.summary()["config_sha256"],
            "config_hash_scope": "public_policy_without_credentials",
            "credential_verifiers_included": False, "secrets_included": False,
            "tls_keypair_verified": True, "tls_certificate_trust_verified": False,
            "tls_certificate_hostname_verified": False,
            "request_deadline_scope": "gateway_receive_after_tls_and_headers",
            "proxy_idle_timeout_s": math.ceil(config.request_timeout_s) + 10,
            "gateway_stop_grace_period_s": 4 * math.ceil(config.shutdown_timeout_s) + 10,
            "configuration_only": True, "container_execution_verified": False,
            "upstream_verified": False, "model_execution_verified": False,
            "gpu_execution_verified": False, "performance_claims_allowed": False}
