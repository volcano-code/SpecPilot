"""Bounded cleanup of a locally created Linux engine session.

Launch and shutdown must use this module together.  A bare Popen object does not
prove that its process owns a separate session once its leader has exited.
Session membership is observed through procfs and signals use pidfds, so a PID
reused between observation and delivery cannot target an unrelated process.
Workers which deliberately create a different session are outside this scope.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any


_PROC = Path("/proc")
_POLL_S = 0.025
_KILL_TIMEOUT_S = 2.0
_MARKER = "_specpilot_phase1_owned_session"


@dataclass(frozen=True)
class _Identity:
    pid: int
    state: str
    ppid: int
    pgid: int
    sid: int
    started: int

    @property
    def live(self) -> bool:
        return self.state not in {"Z", "X", "x"}


@dataclass
class _OwnedSession:
    creator_pid: int
    leader: _Identity
    result: dict | None = None


def _identity(pid: int) -> _Identity:
    # comm may contain spaces and ')' characters; fields after its final ')' are
    # stable kernel fields (state=3, ppid=4, pgrp=5, session=6, starttime=22).
    fields = (_PROC / str(pid) / "stat").read_text(encoding="utf-8").rsplit(")", 1)[1].split()
    if len(fields) < 20:
        raise RuntimeError("Incomplete procfs process identity")
    return _Identity(pid, fields[0], int(fields[1]), int(fields[2]),
                     int(fields[3]), int(fields[19]))


def _same_process(a: _Identity, b: _Identity) -> bool:
    # Process state and parent may change on exit/reparenting.  Start time and
    # the owned session must remain equal; process groups within a session may
    # legitimately differ between workers.
    return (a.pid, a.sid, a.started) == (b.pid, b.sid, b.started)


def process_support() -> dict:
    """Read-only capability check; never sends a signal or launches a child."""
    supported = (sys.platform.startswith("linux") and _PROC.is_dir()
                 and hasattr(os, "pidfd_open") and hasattr(signal, "pidfd_send_signal"))
    if supported:
        try:
            descriptor = os.pidfd_open(os.getpid(), 0)
            os.close(descriptor)
            _identity(os.getpid())
        except (OSError, ValueError, IndexError, RuntimeError):
            supported = False
    return {"supported": supported, "scope": "linux_owned_session_procfs_pidfd"}


def start_owned_process(command: list[str], **kwargs: Any) -> subprocess.Popen:
    """Create a new session and retain the identity needed for orphan cleanup."""
    if not process_support()["supported"]:
        raise RuntimeError("Phase 1 process supervision requires Linux procfs and pidfd support")
    if (not isinstance(command, (list, tuple)) or not command
            or any(not isinstance(arg, str) or not arg or "\x00" in arg for arg in command)):
        raise ValueError("command must be a nonempty argv of nonempty strings")
    if kwargs.get("shell", False) or kwargs.get("preexec_fn") is not None:
        raise ValueError("Owned engine launch forbids shell and preexec_fn")
    if kwargs.get("start_new_session", True) is not True:
        raise ValueError("Owned engine must start a new session")
    if kwargs.get("process_group", -1) not in (-1, None):
        raise ValueError("Owned engine process group is managed by its new session")
    kwargs["start_new_session"] = True
    process = subprocess.Popen(command, **kwargs)
    leader = None
    try:
        # Read before poll()/wait(): even a fast child remains a procfs-visible
        # zombie until it is reaped.  Its start time binds subsequent inspection.
        leader = _identity(process.pid)
        if leader.sid != process.pid or leader.pgid != process.pid:
            raise RuntimeError("New engine did not establish its own session")
        setattr(process, _MARKER, _OwnedSession(os.getpid(), leader))
    except BaseException:
        # A failure/interruption after a valid session identity was observed
        # still needs orphan cleanup, not only a signal to the leader.  Callers
        # defer signals across this function and assignment of its return value
        # so they cannot lose the handle at that handoff boundary.
        if leader is not None and leader.sid == process.pid:
            setattr(process, _MARKER, _OwnedSession(os.getpid(), leader))
            stop_owned_process(process, 0.1)
        else:
            # No unverified session is signalled on a failed identity read.
            process.kill()
            process.wait(timeout=_KILL_TIMEOUT_S)
        raise
    return process


def _members(owned: _OwnedSession) -> dict[int, _Identity]:
    leader = owned.leader
    # If the original leader PID has been reused, fail closed before signals.
    try:
        current = _identity(leader.pid)
    except FileNotFoundError:
        current = None
    if current is not None and not _same_process(current, leader):
        raise RuntimeError("Owned session leader identity changed")
    members = {}
    for path in _PROC.iterdir():
        if not path.name.isdecimal():
            continue
        try:
            item = _identity(int(path.name))
        except (FileNotFoundError, ProcessLookupError):
            continue
        if item.sid != leader.sid or not item.live:
            continue
        if item.pid in (1, os.getpid()) or item.started < leader.started:
            raise RuntimeError("Owned session contains an invalid process identity")
        members[item.pid] = item
    return members


def _signal_member(member: _Identity, owned: _OwnedSession, sig: int) -> bool:
    """Signal exactly the observed process, never a later owner of its PID."""
    if member.pid in (1, os.getpid()) or member.sid != owned.leader.sid:
        raise RuntimeError("Refusing to signal a foreign process")
    try:
        descriptor = os.pidfd_open(member.pid, 0)
    except ProcessLookupError:
        return False
    try:
        try:
            current = _identity(member.pid)
        except (FileNotFoundError, ProcessLookupError):
            return False
        if not _same_process(current, member) or not current.live:
            return False
        signal.pidfd_send_signal(descriptor, sig, None, 0)
        return True
    except ProcessLookupError:
        return False
    finally:
        os.close(descriptor)


def stop_owned_process(process: subprocess.Popen, timeout_s: float) -> dict:
    """Drain an engine, then clean its session even if the leader exited early.

    ``timeout_s`` is the total graceful-shutdown budget.  A further two seconds
    bounds forced cleanup.  A clean result means no live member was observed in
    the originally created session; it does not attest GPU memory reclamation.
    """
    if (isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float))
            or not math.isfinite(timeout_s) or timeout_s <= 0):
        raise ValueError("timeout_s must be positive and finite")
    owned = getattr(process, _MARKER, None)
    if not isinstance(owned, _OwnedSession) or owned.creator_pid != os.getpid():
        raise ValueError("Process was not created by this supervisor")
    if (owned.leader.pid != process.pid or owned.leader.sid != process.pid
            or process.pid in (1, os.getpid(), os.getsid(0), os.getpgrp())):
        raise ValueError("Process does not identify an owned engine session")
    if owned.result is not None:
        return dict(owned.result)

    started = time.monotonic()
    deadline = started + timeout_s
    members = _members(owned)
    signalled_term: set[tuple[int, int]] = set()
    leader_was_alive = process.pid in members
    if leader_was_alive and _signal_member(members[process.pid], owned, signal.SIGTERM):
        signalled_term.add((process.pid, members[process.pid].started))
    # The live parent gets the entire grace window to dispatch worker shutdown.
    # If it exits, remaining session members receive TERM without depending on
    # parent-child ancestry, which has already been lost through reparenting.
    while members and time.monotonic() < deadline:
        process.poll()
        if process.pid not in members:
            for item in members.values():
                key = (item.pid, item.started)
                if key not in signalled_term and _signal_member(item, owned, signal.SIGTERM):
                    signalled_term.add(key)
        time.sleep(min(_POLL_S, max(0.0, deadline - time.monotonic())))
        members = _members(owned)

    forced = bool(members)
    signalled_kill: set[tuple[int, int]] = set()
    if forced:
        kill_deadline = time.monotonic() + _KILL_TIMEOUT_S
        while members and time.monotonic() < kill_deadline:
            for item in members.values():
                key = (item.pid, item.started)
                if key not in signalled_kill and _signal_member(item, owned, signal.SIGKILL):
                    signalled_kill.add(key)
            process.poll()
            time.sleep(min(_POLL_S, max(0.0, kill_deadline - time.monotonic())))
            members = _members(owned)
    process.poll()
    result = {
        "method": ("session_sigkill" if forced else "parent_sigterm" if leader_was_alive
                   else "orphan_session_sigterm" if signalled_term else "already_exited"),
        "forced": forced, "exit_code": process.returncode, "clean": not members,
        "remaining_pids": sorted(members), "term_signalled": len(signalled_term),
        "kill_signalled": len(signalled_kill),
        "elapsed_s": time.monotonic() - started,
        "scope": "linux_owned_session_procfs_pidfd",
    }
    if result["clean"]:
        owned.result = dict(result)
    return result
