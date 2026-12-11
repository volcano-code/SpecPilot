"""Linux single-owner service state with a fresh evidence directory per start."""
from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import stat
import uuid

from .service import load_service_config, run_service


def _private_directory(path):
    """Accept a private directory owned by this uid; never change existing modes."""
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = path.lstat()
    if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid()
            or stat.S_IMODE(info.st_mode) != 0o700):
        raise ValueError("Managed service directories must be owned private directories (0700)")


@contextmanager
def _state_lock(state_dir):
    try:
        import fcntl
    except ImportError:
        raise RuntimeError("Managed service requires Linux filesystem locking") from None
    root = Path(state_dir).expanduser().absolute()
    _private_directory(root)
    root_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    lock_fd = None
    try:
        lock_fd = os.open("service.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW,
                          0o600, dir_fd=root_fd)
        info = os.fstat(lock_fd)
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                or info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o600):
            raise ValueError("Managed service lock must be an owned private regular file")
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Managed service state already has an active owner") from None
        runs = root / "runs"
        _private_directory(runs)
        yield runs
    finally:
        # Keep the same lock inode across restarts. Unlinking it would let a new
        # owner acquire a different lock while an older waiter still held this one.
        if lock_fd is not None:
            os.close(lock_fd)
        os.close(root_fd)


def run_managed(config_path, state_dir, *, host="127.0.0.1", port=18080):
    """Load policy once, lock state, then run with an unused audit destination.

    Prior run directories are preserved, including interrupted captures. This
    is per-run operational log retention, not automatic audit history deletion.
    """
    if host != "127.0.0.1" or type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("Service listener must be 127.0.0.1 with a valid port")
    config = load_service_config(config_path)
    if config.access is None or config.access.mode != "bearer":
        raise ValueError("Managed service requires bearer authentication")
    if config.operational_log is None:
        raise ValueError("Managed service requires bounded operational logging")
    with _state_lock(state_dir) as runs:
        destination = runs / uuid.uuid4().hex
        # run_service receives the already validated immutable policy; it must
        # not re-read a replaced configuration after checking the managed profile.
        return run_service(config, destination, host=host, port=port)
