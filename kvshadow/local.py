"""Process-local ownership for trusted, private Unix directories and listeners."""
import fcntl
import os
import secrets
import signal
import socketserver
import stat
import time
from contextlib import AbstractContextManager
from pathlib import Path

from .native import private_dir


class Writer(AbstractContextManager):
    """One cooperating writer per local directory. No PID file or stale lock."""

    def __init__(self, root):
        self.root = private_dir(root)
        self.pid = os.getpid()
        self.fd = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.check()
        except BaseException as exc:
            self.close()
            if isinstance(exc, BlockingIOError):
                raise ValueError("directory already has an active writer") from None
            raise

    def check(self):
        if (self.fd is None or self.pid != os.getpid()
                or not os.path.samestat(os.fstat(self.fd), private_dir(self.root).lstat())):
            raise ValueError("writer lost directory ownership")

    def replace(self, name, raw, *, expected):
        """Pin temporary file creation, publication and cleanup to the locked inode."""
        if not name or name in (".", "..") or Path(name).name != name:
            raise ValueError("invalid output name")
        self.check()
        stage = ".kv-" + secrets.token_hex(12)
        fd = os.open(stage, os.O_CREAT | os.O_WRONLY | os.O_EXCL, 0o600, dir_fd=self.fd)
        saved = os.fstat(fd)

        def check_stage(links=1):
            current = os.stat(stage, dir_fd=self.fd, follow_symlinks=False)
            if (not os.path.samestat(saved, current) or current.st_nlink != links
                    or current.st_ctime_ns != saved.st_ctime_ns
                    or current.st_size != saved.st_size):
                raise ValueError("changed publication staging file")

        try:
            with os.fdopen(fd, "wb") as f:
                f.write(raw)
                f.flush()
                saved = os.fstat(fd)
                self.check()
                check_stage()
                if expected is None:
                    os.link(stage, name, src_dir_fd=self.fd, dst_dir_fd=self.fd)
                    saved = os.fstat(fd)
                    check_stage(2)
                    os.unlink(stage, dir_fd=self.fd)
                else:
                    current = os.stat(name, dir_fd=self.fd, follow_symlinks=False)
                    if (not os.path.samestat(expected, current) or current.st_nlink != 1
                            or current.st_ctime_ns != expected.st_ctime_ns):
                        raise ValueError("changed publication target")
                    os.replace(stage, name, src_dir_fd=self.fd, dst_dir_fd=self.fd)
                stage = None
                published = os.fstat(fd)
                current = os.stat(name, dir_fd=self.fd, follow_symlinks=False)
                if (not os.path.samestat(published, current) or current.st_nlink != 1
                        or current.st_size != len(raw) or current.st_ctime_ns != published.st_ctime_ns):
                    raise ValueError("publication replaced before confirmation")
                return published
        finally:
            if stage is not None:
                try:
                    check_stage()
                    os.unlink(stage, dir_fd=self.fd)
                except (FileNotFoundError, ValueError):
                    pass

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None

    def __exit__(self, *args):
        self.close()


def frame(sock, limit, timeout):
    """One newline-terminated message with an absolute read deadline."""
    deadline = time.monotonic() + timeout
    raw = bytearray()
    while len(raw) < limit:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("frame timeout")
        sock.settimeout(remaining)
        data = sock.recv(min(limit - len(raw), 65536))
        if not data:
            break
        raw.extend(data)
        if b"\n" in data:
            if raw.endswith(b"\n") and raw.count(b"\n") == 1:
                if time.monotonic() >= deadline:
                    raise TimeoutError("frame timeout")
                return raw
            break
    raise ValueError("invalid frame")


class LocalServer(socketserver.UnixStreamServer):
    """Never unlink another listener on failed bind or during a rollback."""

    _bound = None
    stopping = False
    drain_at = None
    accept_feedback = False

    def server_bind(self):
        super().server_bind()
        self._bound = Path(self.server_address).lstat()

    def owns_listener(self):
        if self._bound is None:
            return False
        try:
            current = Path(self.server_address).lstat()
        except OSError:
            return False
        return (stat.S_ISSOCK(current.st_mode) and current.st_nlink == 1
                and os.path.samestat(self._bound, current)
                and self._bound.st_ctime_ns == current.st_ctime_ns)

    def listener_lost(self):
        raise RuntimeError("listener removed or replaced")

    def server_close(self):
        super().server_close()
        if self.owns_listener():
            Path(self.server_address).unlink(missing_ok=True)
        self._bound = None

    def verify_request(self, request, client_address):
        return not self.stopping and (self.drain_at is None or self.accept_feedback)

    def draining(self, notify):
        return False

    def ready_to_serve(self):
        return True

    def run(self, notify=None):
        # CLI only. Finish the current handler on SIGTERM, never interrupt a
        # summary write. shutdown() would deadlock in the server's own thread.
        def drain(*_):
            if self.drain_at is None:
                self.drain_at = time.monotonic()

        previous = signal.signal(signal.SIGTERM, drain)
        self.timeout = .25
        try:
            ready = False
            while not self.stopping:
                if not self.owns_listener():
                    self.listener_lost()
                    break
                if not ready and notify and self.drain_at is None:
                    if not self.ready_to_serve():
                        break
                    if self.drain_at is not None:
                        # SIGTERM arrived while ownership was being checked.
                        # Enter the normal feedback drain without advertising
                        # a new writer to the supervisor.
                        continue
                    notify("ready")
                    ready = True
                    if not self.owns_listener():
                        self.listener_lost()
                        break
                    if not self.ready_to_serve():
                        break
                if self.drain_at is not None and not self.draining(notify):
                    break
                self.handle_request()
        finally:
            signal.signal(signal.SIGTERM, previous)
