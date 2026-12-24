"""Optional vLLM 0.35 scheduler hook. The built-in fs tier alone owns storage."""
from importlib.metadata import version
import logging

from vllm.v1.kv_offload.base import LookupResult, ReqContext, make_offload_key
from vllm.v1.kv_offload.tiering.base import (
    ParentManager,
    SecondaryTierManager,
    SecondaryTierRequestContext,
)

from .hardware import require_tier
from .hints import Inbox


class AgentHints(SecondaryTierManager):
    @staticmethod
    def check_api():
        if (version("vllm").split("+")[0] != "0.35.0"
                or not hasattr(ParentManager, "create_store_job")
                or hasattr(ParentManager, "claim_hits")
                or not hasattr(SecondaryTierManager, "serve_external_requests")):
            raise ValueError("Agent hints require the vLLM 0.35.0 promotion API")

    def __init__(self, directory, generation, block_tokens, **kwargs):
        require_tier()
        self.check_api()
        if kwargs.get("access_mode") != "read":
            raise ValueError("hint endpoint must be read-only")
        super().__init__(**kwargs)
        spec = self._offloading_spec
        groups = spec.config.groups
        if (len(groups) != 1 or groups[0].group_id != 0
                or groups[0].sliding_window_size_in_chunks is not None
                or spec.blocks_per_chunk != 1 or spec.tokens_per_hash != groups[0].tokens_per_block
                or spec.tokens_per_hash != block_tokens):
            raise ValueError("hints require full attention and one hash per chunk")
        try:
            self.inbox = Inbox(directory, generation, self._primary_kv_view.nbytes,
                               self.block_size_bytes)
        except (OSError, ValueError):
            logging.getLogger(__name__).warning("Agent hints disabled: private socket unavailable")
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
        return ()

    def has_pending_work(self):
        try:
            return not self.disabled and self.inbox.pending()
        except OSError:
            self.disabled = True
            return False

    def serve_external_requests(self, parent):
        if not self.disabled:
            try:
                self.inbox.poll(parent, ReqContext, make_offload_key)
            except Exception:
                self.inbox.stats["errors"] += 1
                self.disabled = True

    def drain_jobs(self):
        if self.inbox is not None:
            self.inbox.reset()

    def shutdown(self):
        if self.inbox is not None:
            self.inbox.close()
