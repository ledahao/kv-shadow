"""Optional tier for engines with a native lookup or claim interface."""
import json
import logging
import os

from vllm.v1.kv_offload.base import LookupResult, ReqContext, make_offload_key
from vllm.v1.kv_offload.tiering.base import (
    JobResult,
    ParentManager,
    SecondaryTierManager,
    SecondaryTierRequestContext,
)

from .hardware import require_tier
from .hints import Inbox
from .layout import Layout, api, runtime_layout


class AgentHints(SecondaryTierManager):
    @staticmethod
    def check_api():
        return api(ParentManager, SecondaryTierManager, ReqContext, JobResult)

    def __init__(self, directory, generation, block_tokens=None, protocol=1, **kwargs):
        require_tier()
        mode = self.check_api()
        self.job_result = JobResult if mode == "claim" else None
        if kwargs.get("access_mode") != "read":
            raise ValueError("hint endpoint must be read-only")
        super().__init__(**kwargs)
        self.inbox = None
        self.profile_stat = None
        try:
            spec = self._offloading_spec
            layout = Layout.from_spec(spec)
            if type(protocol) is not int:
                raise ValueError("hint protocol")
            if protocol == 1:
                if (type(block_tokens) is not int or layout.unit != block_tokens or len(layout.groups) != 1 or
                        layout.groups[0].id != 0 or layout.groups[0].window or
                        layout.alignment != layout.unit):
                    raise ValueError("legacy hint layout")
            elif protocol != 2:
                raise ValueError("hint protocol")
            self.inbox = Inbox(directory, generation, self._primary_kv_view.nbytes,
                               self.block_size_bytes, layout if protocol == 2 else None)
            self.profile = runtime_layout(spec, self.block_size_bytes, generation,
                                          self._primary_kv_view.nbytes)
            self.profile.update(api=mode, protocol=protocol)
            if protocol == 2:
                self.profile_path = self.inbox.path.parent / "layout.json"
                fd = os.open(self.profile_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                with os.fdopen(fd, "w") as output:
                    try:
                        json.dump(self.profile, output)
                        output.flush()
                    finally:
                        self.profile_stat = os.fstat(fd)
            logging.getLogger(__name__).info("KV Shadow layout %s", json.dumps(self.profile))
        except (OSError, ValueError, AttributeError, TypeError):
            logging.getLogger(__name__).warning("Agent hints disabled: check layout and private socket")
            self.shutdown()
            self.inbox = None
        self.disabled = self.inbox is None

    def on_new_request(self, req_context):
        return SecondaryTierRequestContext(receives_stores=False)

    def lookup(self, key, req_context):
        return LookupResult.MISS

    def submit_store(self, job_metadata):
        raise RuntimeError("hint endpoint cannot store")

    def submit_load(self, job_metadata):
        raise RuntimeError("hint endpoint cannot serve KV")

    def get_finished_jobs(self):
        return self.inbox.finished() if self.inbox is not None else ()

    def has_pending_work(self):
        try:
            return not self.disabled and self.inbox.pending()
        except OSError:
            self.disabled = True
            return False

    def serve_external_requests(self, parent):
        if not self.disabled:
            try:
                self.inbox.poll(parent, ReqContext, make_offload_key, self.job_result)
            except Exception:
                self.inbox.stats["errors"] += 1
                self.disabled = True

    def drain_jobs(self):
        if self.inbox is not None:
            self.inbox.reset()

    def shutdown(self):
        if self.profile_stat is not None:
            try:
                current = self.profile_path.lstat()
                if (os.path.samestat(current, self.profile_stat) and current.st_nlink == 1
                        and current.st_ctime_ns == self.profile_stat.st_ctime_ns
                        and current.st_size == self.profile_stat.st_size):
                    self.profile_path.unlink()
            except OSError:
                pass
            self.profile_stat = None
        if self.inbox is not None:
            self.inbox.close()
