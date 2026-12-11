"""Bounded, immutable bearer-key configuration for the service gateway.

Only SHA-256 verifiers belong in configuration. Authentication identifies a
tenant from a configured verifier; client-supplied tenant labels have no role.
Key rotation means adding a verifier, restarting, then removing the old one.
This module does not implement JWT, OAuth, SSO, or request authorization rules.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import re
import secrets
import tempfile


_TENANT_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z")
_VERIFIER = re.compile(r"[0-9a-f]{64}\Z")
_BEARER = re.compile(rb"(?i:Bearer) ([A-Za-z0-9_-]{43,128})\Z")


def _verifiers(value, label):
    """Copy a short verifier collection without disclosing supplied values."""
    if type(value) not in (list, tuple) or not 1 <= len(value) <= 4:
        raise ValueError(f"{label} must contain between one and four verifiers")
    if any(type(item) is not str or _VERIFIER.fullmatch(item) is None for item in value):
        raise ValueError(f"{label} must contain lowercase SHA-256 verifiers")
    if len(set(value)) != len(value):
        raise ValueError("Service access verifiers must be unique")
    return tuple(value)


@dataclass(frozen=True, slots=True)
class TenantPolicy:
    tenant_id: str
    token_sha256: tuple[str, ...] = field(repr=False)
    max_active_requests: int
    max_queued_requests: int
    request_timeout_s: float
    max_request_bytes: int
    max_output_tokens: int
    requests_per_minute: int
    burst: int

    def __post_init__(self):
        if type(self.tenant_id) is not str or _TENANT_ID.fullmatch(self.tenant_id) is None:
            raise ValueError("tenant_id must be a bounded ASCII alias")
        verifiers = _verifiers(self.token_sha256, "token_sha256")
        for name, lower, upper in (
            ("max_active_requests", 1, 256),
            ("max_queued_requests", 0, 4096),
            ("max_request_bytes", 256, 1048576),
            ("max_output_tokens", 1, 65536),
            ("requests_per_minute", 1, 100000),
            ("burst", 1, 100000),
        ):
            value = getattr(self, name)
            if type(value) is not int or not lower <= value <= upper:
                raise ValueError(f"{name} must be an integer in [{lower}, {upper}]")
        timeout = self.request_timeout_s
        if (type(timeout) not in (int, float) or not 0 < timeout <= 3600
                or not math.isfinite(timeout)):
            raise ValueError("request_timeout_s must be finite, positive and at most 3600")
        object.__setattr__(self, "token_sha256", verifiers)

    @classmethod
    def from_dict(cls, value):
        names = {item.name for item in fields(cls)}
        if type(value) is not dict or set(value) != names:
            raise ValueError("Tenant policy has unknown or missing fields")
        if type(value["token_sha256"]) is not list:
            raise ValueError("token_sha256 must be a list of verifiers")
        return cls(**value)

    def as_dict(self):
        return {item.name: list(self.token_sha256) if item.name == "token_sha256"
                else getattr(self, item.name) for item in fields(self)}

    def public_dict(self):
        return {**{item.name: getattr(self, item.name) for item in fields(self)
                   if item.name != "token_sha256"}, "key_count": len(self.token_sha256)}


@dataclass(frozen=True, slots=True)
class AccessConfig:
    mode: str
    tenants: tuple[TenantPolicy, ...] = ()
    admin_token_sha256: tuple[str, ...] = field(default=(), repr=False)

    def __post_init__(self):
        if type(self.mode) is not str or self.mode not in ("local", "bearer"):
            raise ValueError("Service access mode must be local or bearer")
        if type(self.tenants) not in (list, tuple):
            raise ValueError("Service access tenants must be a list or tuple")
        tenants = tuple(self.tenants)
        if self.mode == "local":
            if (tenants or type(self.admin_token_sha256) not in (list, tuple)
                    or self.admin_token_sha256):
                raise ValueError("Local service access cannot configure tenants or admin verifiers")
            object.__setattr__(self, "tenants", ())
            object.__setattr__(self, "admin_token_sha256", ())
            return
        if not 1 <= len(tenants) <= 128 or any(type(item) is not TenantPolicy for item in tenants):
            raise ValueError("Bearer service access requires between one and 128 tenant policies")
        admin_verifiers = _verifiers(self.admin_token_sha256, "admin_token_sha256")
        aliases, verifiers = set(), set(admin_verifiers)
        for tenant in tenants:
            if tenant.tenant_id in aliases:
                raise ValueError("Service tenant aliases must be unique")
            aliases.add(tenant.tenant_id)
            for verifier in tenant.token_sha256:
                if verifier in verifiers:
                    raise ValueError("Service access verifiers must be unique")
                verifiers.add(verifier)
        object.__setattr__(self, "tenants", tenants)
        object.__setattr__(self, "admin_token_sha256", admin_verifiers)

    @classmethod
    def from_dict(cls, value):
        if type(value) is not dict:
            raise ValueError("Service access configuration must be an object")
        if type(value.get("mode")) is not str or value["mode"] not in ("local", "bearer"):
            raise ValueError("Service access mode must be local or bearer")
        if value.get("mode") == "local":
            if set(value) != {"mode"}:
                raise ValueError("Local service access accepts only the mode field")
            return cls(mode="local")
        if value.get("mode") != "bearer" or set(value) != {"mode", "tenants", "admin_token_sha256"}:
            raise ValueError("Bearer service access has unknown or missing fields")
        if type(value["tenants"]) is not list or not 1 <= len(value["tenants"]) <= 128:
            raise ValueError("Bearer service access requires between one and 128 tenant policies")
        if type(value["admin_token_sha256"]) is not list:
            raise ValueError("admin_token_sha256 must be a list of verifiers")
        return cls(mode="bearer", tenants=tuple(TenantPolicy.from_dict(item) for item in value["tenants"]),
                   admin_token_sha256=value["admin_token_sha256"])

    def as_dict(self):
        if self.mode == "local":
            return {"mode": "local"}
        return {"mode": self.mode, "tenants": [item.as_dict() for item in self.tenants],
                "admin_token_sha256": list(self.admin_token_sha256)}

    def public_dict(self):
        if self.mode == "local":
            return {"mode": "local"}
        return {"mode": self.mode, "tenants": [item.public_dict() for item in self.tenants],
                "admin_key_count": len(self.admin_token_sha256)}


class AuthenticationError(Exception):
    """A deliberately uniform error for missing, malformed and unknown keys."""

    code = "unauthorized"

    def __init__(self):
        super().__init__(self.code)


@dataclass(frozen=True, slots=True)
class Principal:
    role: str
    tenant: TenantPolicy | None = None

    def __post_init__(self):
        if (type(self.role) is not str or self.role not in ("tenant", "admin")
                or (self.role == "tenant" and type(self.tenant) is not TenantPolicy)
                or (self.role == "admin" and self.tenant is not None)):
            raise ValueError("Invalid authenticated service principal")


class Authenticator:
    """Authenticate ASGI byte header pairs without retaining the bearer token."""

    __slots__ = ("_entries",)

    def __init__(self, access):
        if type(access) is not AccessConfig or access.mode != "bearer":
            raise ValueError("Bearer authentication requires bearer access configuration")
        self._entries = tuple(
            (verifier, Principal(role="tenant", tenant=tenant))
            for tenant in access.tenants for verifier in tenant.token_sha256
        ) + tuple((verifier, Principal(role="admin")) for verifier in access.admin_token_sha256)

    def authenticate(self, headers):
        if type(headers) not in (list, tuple):
            raise AuthenticationError()
        authorization = None
        for header in headers:
            if type(header) not in (list, tuple) or len(header) != 2:
                raise AuthenticationError()
            name, value = header
            if type(name) is not bytes or type(value) is not bytes or not name.isascii():
                raise AuthenticationError()
            if name.lower() == b"authorization":
                if authorization is not None:
                    raise AuthenticationError()
                authorization = value
        if authorization is None or len(authorization) > 512 or not authorization.isascii():
            raise AuthenticationError()
        match = _BEARER.fullmatch(authorization)
        if match is None:
            raise AuthenticationError()
        digest = hashlib.sha256(match.group(1)).hexdigest()
        principal = None
        # Every configured verifier is compared, including after a match. The
        # strict configuration bounds keep this scan finite (at most 516 keys).
        for verifier, candidate in self._entries:
            matches = hmac.compare_digest(digest, verifier)
            if matches:
                principal = candidate
        if principal is None:
            raise AuthenticationError()
        return principal


def create_service_key(path):
    """Write a new private key file; return only its verifier and public facts.

    The JSON file contains ``token`` and ``token_sha256``. A complete private
    file is published at mode 0600 with an exclusive hard link; existing files
    and symlinks are rejected. Failure cleanup never unlinks the destination.
    The report is suitable for CLI output and never includes the plaintext key.
    """
    try:
        target = Path(path).expanduser()
        token = secrets.token_urlsafe(32)
        digest = hashlib.sha256(token.encode("ascii")).hexdigest()
        payload = json.dumps({"token": token, "token_sha256": digest}, sort_keys=True, indent=2) + "\n"
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        # A private staging directory keeps partial files off the destination
        # path. Using the same parent keeps the final hard link on one volume.
        with tempfile.TemporaryDirectory(prefix=".specpilot-key-", dir=target.parent) as temporary:
            os.chmod(temporary, 0o700)
            staged = Path(temporary) / "key.json"
            descriptor = os.open(staged, flags, 0o600)
            try:
                os.fchmod(descriptor, 0o600)
                with os.fdopen(descriptor, "w", encoding="ascii", closefd=False) as stream:
                    stream.write(payload)
                    stream.flush()
                    os.fsync(stream.fileno())
            finally:
                os.close(descriptor)
            # link() fails if *any* destination entry exists, including a
            # dangling symlink. Cleanup only removes the private staging tree.
            os.link(staged, target, follow_symlinks=False)
    except FileExistsError:
        raise ValueError("Service key file already exists") from None
    except (OSError, TypeError, ValueError, RuntimeError):
        raise ValueError("Service key file could not be created") from None
    return {"schema_version": 1, "operation": "service_key_create", "passed": True,
            "token_sha256": digest, "file_mode": "0600", "algorithm": "sha256"}
