from vllm.v1.kv_offload.tiering.fs.manager import (
    FileSystemTierManager,
    LookupResult,
    _JobRecord,
)

from ..hardware import require_tier
from .arena import Arena


class KVShadow(FileSystemTierManager):
    def __init__(self, generation, root_dir, **kwargs):
        require_tier()
        super().__init__(root_dir=root_dir, **kwargs)
        try:
            self.arena = Arena(root_dir, self._block_size, generation)
        except BaseException:
            super().shutdown()
            raise
        print(
            "KVShadow ready",
            self._block_size,
            self.arena.capacity,
            len(self.arena.index),
            flush=True,
        )

    def lookup(self, key, req_context):
        return LookupResult.HIT if key in self.arena.index else LookupResult.MISS

    def _submit(self, j, store):
        rec = self._job_records[j.job_id] = _JobRecord(j)

        def task():
            if not store:
                try:
                    if not self._materialize_under_lock(j):
                        return
                except Exception as exc:
                    self._job_errors[j.job_id] = exc
                    raise
            rec.transferred_blocks = 0
            rec.transferred_blocks = self.arena.transfer(
                j.keys, j.chunk_ids, self._primary_kv_view, store
            )

        submit = self._pool.enqueue_store if store else self._pool.enqueue_load
        submit(j.job_id, 1, [task])

    def submit_store(self, job_metadata):
        self._submit(job_metadata, True)

    def submit_load(self, job_metadata):
        self._submit(job_metadata, False)

    def shutdown(self):
        try:
            super().shutdown()
        finally:
            self.arena.close()
