"""Process-local ownership for trusted, private Unix directories and listeners."""
import fcntl
import os
import secrets
import signal
import socketserver
import stat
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

    def replace(self, name, raw):
        """Pin temporary file creation, publication and cleanup to the locked inode."""
        if not name or name in (".", "..") or Path(name).name != name:
            raise ValueError("invalid output name")
        self.check()
        stage = ".kv-" + secrets.token_hex(12)
        fd = os.open(stage, os.O_CREAT | os.O_WRONLY | os.O_EXCL, 0o600, dir_fd=self.fd)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(raw)
                f.flush()
                os.replace(stage, name, src_dir_fd=self.fd, dst_dir_fd=self.fd)
                return os.fstat(fd)
        finally:
            try:
                os.unlink(stage, dir_fd=self.fd)
            except FileNotFoundError:
                pass

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None

    def __exit__(self, *args):
        self.close()


class LocalServer(socketserver.UnixStreamServer):
    """Never unlink another listener on failed bind or during a rollback."""

    _bound = None
    stopping = False

    def server_bind(self):
        super().server_bind()
        self._bound = Path(self.server_address).lstat()

    def server_close(self):
        super().server_close()
        bound, self._bound = self._bound, None
        if bound is not None:
            path = Path(self.server_address)
            try:
                current = path.lstat()
                if stat.S_ISSOCK(current.st_mode) and os.path.samestat(bound, current):
                    path.unlink()
            except FileNotFoundError:
                pass

    def verify_request(self, request, client_address):
        return not self.stopping

    def run(self):
        # CLI only. Finish the current handler on SIGTERM, never interrupt a
        # summary write. shutdown() would deadlock in the server's own thread.
        def drain(*_):
            self.stopping = True

        previous = signal.signal(signal.SIGTERM, drain)
        self.timeout = .25
        try:
            while not self.stopping:
                self.handle_request()
        finally:
            signal.signal(signal.SIGTERM, previous)
