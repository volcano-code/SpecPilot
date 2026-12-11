"""Observe local TCP listener ownership through Linux procfs, without signals."""

from __future__ import annotations

import ipaddress
from pathlib import Path
import re
import struct
import subprocess


PROC_ROOT = Path("/proc")


def _listener_inodes(port: int) -> set[str]:
    inodes = set()
    for name, width in (("tcp", 8), ("tcp6", 32)):
        table = PROC_ROOT / "net" / name
        try:
            lines = table.read_text(encoding="ascii").splitlines()
        except FileNotFoundError:
            if name == "tcp6":
                continue  # IPv6 can be disabled in this network namespace.
            raise
        if not lines or "local_address" not in lines[0]:
            raise ValueError("Malformed TCP listener table")
        for line in lines[1:]:
            if not line.strip():
                continue
            fields = line.split()
            if len(fields) < 10:
                raise ValueError("Malformed TCP listener row")
            if fields[3] != "0A":
                continue
            address, encoded_port = fields[1].rsplit(":", 1)
            if int(encoded_port, 16) != port:
                continue
            if len(address) != width:
                raise ValueError("Malformed TCP listener address")
            # procfs prints each 32-bit address word in native integer order.
            packed = b"".join(struct.pack("=I", int(address[index:index + 8], 16))
                              for index in range(0, width, 8))
            host = ipaddress.ip_address(packed)
            if isinstance(host, ipaddress.IPv6Address) and host.ipv4_mapped:
                host = host.ipv4_mapped
            relevant = host.is_unspecified or host == ipaddress.ip_address("127.0.0.1")
            if relevant:
                inode = fields[9]
                if not inode.isdecimal() or int(inode) <= 0:
                    raise ValueError("A TCP listener has no valid socket inode")
                inodes.add(inode)
    return inodes


def _identity(pid: int) -> tuple[int, int]:
    # The process name can contain spaces or ')'; split after its last ')'.
    fields = (PROC_ROOT / str(pid) / "stat").read_text(encoding="utf-8").rsplit(")", 1)[1].split()
    if len(fields) < 20 or fields[0] in {"Z", "X", "x"}:
        raise ProcessLookupError("A process in the observed tree is no longer live")
    return int(fields[1]), int(fields[19])  # parent PID, kernel start time


def _process_tree(root_pid: int) -> dict[int, tuple[int, int]]:
    pending = [(root_pid, None)]
    observed: dict[int, tuple[int, int]] = {}
    seen = set()
    parent_snapshot: dict[int, tuple[int, int]] | None = None
    while pending:
        pid, expected_parent = pending.pop()
        if pid in seen:
            continue
        seen.add(pid)
        if len(seen) > 4096:
            raise ValueError("Owned process tree exceeds the inspection limit")
        try:
            identity = _identity(pid)
            if expected_parent is not None and identity[0] != expected_parent:
                continue  # Do not trust an exited/reused or reparented child PID.
            task_root = PROC_ROOT / str(pid) / "task"
            child_file_read = False
            for task in task_root.iterdir():
                if task.name.isdecimal():
                    try:
                        children = (task / "children").read_text(encoding="ascii").split()
                    except FileNotFoundError:
                        continue  # A thread can finish while its siblings live.
                    child_file_read = True
                    for child in children:
                        if not child.isdecimal() or int(child) <= 0:
                            raise ValueError("Malformed procfs child process ID")
                        pending.append((int(child), pid))
            if not child_file_read:
                # Some Linux kernels omit the optional task/children interface.
                # PPID and start time are still available in procfs stat; only
                # missing children files trigger this fallback, never denial of
                # permission to inspect a live process.
                if parent_snapshot is None:
                    parent_snapshot = {}
                    for entry in PROC_ROOT.iterdir():
                        if entry.name.isdecimal():
                            try:
                                parent_snapshot[int(entry.name)] = _identity(int(entry.name))
                            except (FileNotFoundError, ProcessLookupError):
                                continue
                pending.extend((child, pid) for child, values in parent_snapshot.items()
                               if values[0] == pid)
            observed[pid] = identity
        except (FileNotFoundError, ProcessLookupError):
            if pid == root_pid:
                raise
    return observed


def assert_listener_owned(process: subprocess.Popen, port: int) -> dict:
    """Require this live engine tree to hold every relevant local listener.

    A successful observation connects an endpoint to current process/file
    descriptor evidence in this Linux namespace. It is not cryptographic
    attestation and cannot prevent a later process or socket change; callers
    repeat it at the readiness and warmup boundaries.
    """
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("Listener port must be an integer from 1 to 65535")
    if type(process.pid) is not int or process.pid <= 0 or process.poll() is not None:
        raise RuntimeError("Owned engine is not alive at listener inspection")
    try:
        listeners = _listener_inodes(port)
        if not listeners:
            raise ValueError("No relevant listener is visible in this network namespace")
        tree = _process_tree(process.pid)
        owners: dict[str, set[int]] = {inode: set() for inode in listeners}
        for pid in tree:
            fd_root = PROC_ROOT / str(pid) / "fd"
            try:
                for descriptor in fd_root.iterdir():
                    try:
                        target = str(descriptor.readlink())
                    except FileNotFoundError:
                        continue
                    match = re.fullmatch(r"socket:\[(\d+)\]", target)
                    if match and match[1] in owners:
                        owners[match[1]].add(pid)
            except FileNotFoundError:
                continue
        # Reobserve process ancestry/start times so an exited/reused PID does
        # not establish ownership from a stale child-list snapshot.
        after = _process_tree(process.pid)
        for inode in owners:
            owners[inode] = {pid for pid in owners[inode]
                             if pid in after and after[pid] == tree[pid]}
        if any(not values for values in owners.values()):
            raise ValueError("A relevant listener is not owned by this live engine tree")
        if _listener_inodes(port) != listeners:
            raise ValueError("Listeners changed during ownership inspection")
        if process.poll() is not None:
            raise ValueError("Owned engine exited during listener inspection")
    except (OSError, ValueError, IndexError) as exc:
        raise RuntimeError("Local listener ownership could not be verified: "
                           + type(exc).__name__) from exc
    return {
        "schema_version": 1, "verified": True, "pid": process.pid, "port": port,
        "listener_inode_count": len(listeners), "processes_inspected": len(tree),
        "listener_owners": {inode: sorted(owners[inode]) for inode in sorted(owners)},
        "scope": "current_linux_namespace_process_tree_and_socket_fds",
        "source_independently_attested": False,
    }
