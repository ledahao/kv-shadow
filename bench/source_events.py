"""Exercise the 109 native file writer's store event in a disposable source fixture."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile

from .source_readback import (DIGEST, OFFLOAD, PROJECT, SUPPORT_DIGEST, UPSTREAM,
                              fingerprint, prepare, verify_support)
from kvshadow.hardware import require_tier
from kvshadow.readback import check
from kvshadow.wire import parse


def exercise(event, layout, hashes, workers):
    from dataclasses import replace
    from types import SimpleNamespace
    from examples.demo import events
    from kvshadow.control import Control
    from kvshadow.vllm_events import offload_events

    config = parse((PROJECT/"examples/control.json.in").read_bytes())
    config["block_tokens"] = layout.unit
    config["sources"]["west"].update(protocol=2, layout_id=layout.signature,
                                     groups=layout.export(), evidence="engine_group")
    stream = events()
    next(stream)
    health = next(stream)
    binding = {k: v for k, v in next(stream).items() if k not in ("rank", "hashes", "medium", "op")}
    binding.update(layout_id=layout.signature, complete_group=True, workers=workers)
    request = SimpleNamespace(request_id="seed", block_hashes=hashes, num_tokens=769,
                              cache_salt="synthetic")
    keys = [h.hex() for h in hashes]

    def translate(source, meta):
        return offload_events(source, meta, layout, request, cache_salt="synthetic")

    def reject(func, *args):
        try:
            func(*args)
        except ValueError:
            return
        raise RuntimeError("contradictory event accepted")

    rows = translate(event, binding)
    check(len(rows) == 5 and {r["group"] for r in rows} == set(range(5))
          and all(r["hashes"] == keys and r["medium"] == "STORAGE" and r["op"] == "store"
                  and r["rank_count"] == 8 for r in rows), "bad event projection")
    reject(translate, replace(event, req_id="unrelated"), binding)
    reject(translate, replace(event, positions=[None, *event.positions[1:]]), binding)
    reject(translate, event, dict(binding, rank_count=4))
    control = Control(config)
    try:
        def matched():
            return control.match("west", "STORAGE", binding["scope"], keys)

        reject(control.handle, dict(rows[-1], workers=4, rank_count=4))
        control.handle(health)
        for row in rows:
            check(matched() == 0, "incomplete layout admitted")
            control.handle(row)
        check(matched() == 768, "complete layout not admitted")
        return dict(groups=len(rows), keys=len(event.keys), matched_tokens=matched(),
                    tp_metadata=workers, incomplete_groups_rejected=True,
                    missing_position_rejected=True, wrong_request_rejected=True,
                    conflicting_width_rejected=True)
    finally:
        control.close()


def probe(dst):
    require_tier()
    from functools import partial
    from unittest.mock import patch
    from kvshadow import readback
    from kvshadow.layout import Layout
    from vllm.v1.kv_offload import base
    from vllm.v1.kv_offload.tiering.factory import SecondaryTierFactory

    original = readback.seed
    factory = SecondaryTierFactory.create_secondary_tier
    reports = []

    def seed(spec, tier, keys, payload):
        # Supply the synthetic scheduler's position map. The file writer,
        # completion callback, event queue and key codecs run unmodified.
        writers = []

        def capture(*args, **kwargs):
            writer = factory(*args, **kwargs)
            writers.append(writer)
            return writer

        positions = {k: (i//5 + 1)*256 for i, k in enumerate(keys)}
        context = partial(base.ReqContext, _offload_key_positions=positions)
        with patch.object(base, "ReqContext", context), \
                patch.object(SecondaryTierFactory, "create_secondary_tier", capture):
            original(spec, tier, keys, payload)
        writer, = writers
        event, = writer.take_events()
        hashes = [base.get_offload_block_hash(k) for k in keys[::5]]
        reports.append(exercise(event, Layout.from_spec(spec), hashes, readback.verify_fixture(spec)))

    with patch.object(readback, "seed", seed):
        readback.phase(DIGEST, scratch=dst.parent, source=dst, write=True,
                       fixture_id=secrets.token_hex(16))
    report, = reports
    print(json.dumps(report, allow_nan=False))


def measure(checkout):
    require_tier()
    adapter = PROJECT/"kvshadow/vllm_events.py"
    digest = hashlib.sha256(adapter.read_bytes()).hexdigest()
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="kvs-events-") as tmp:
        dst = Path(tmp).resolve()/"src"
        prepare(checkout, dst)
        code = ("import sys; sys.path[:0]=sys.argv[1:3]; from pathlib import Path; "
                "from bench.source_events import probe; probe(Path(sys.argv[2]))")
        child = subprocess.run([sys.executable, "-I", "-B", "-X", "pycache_prefix="+tmp+"/cache",
                                "-c", code, str(PROJECT), str(dst)], cwd=tmp,
                               env=dict(os.environ, CUDA_VISIBLE_DEVICES="", TMPDIR=tmp),
                               stdin=subprocess.DEVNULL, capture_output=True, timeout=30)
        check(child.returncode == 0 and len(child.stdout) <= 1024, "source event check failed")
        result = parse(child.stdout)
        verify_support(dst)
        source = fingerprint(dst/OFFLOAD)
        check(source["source_sha256"] == DIGEST and hashlib.sha256(adapter.read_bytes()).hexdigest()
              == digest, "source event fixture changed")
    return dict(schema="kv-shadow.offload-events.v1", source="synthetic", upstream=UPSTREAM,
                reference="native-109.json", python=sys.version.split()[0], adapter_sha256=digest,
                support_sha256=SUPPORT_DIGEST, target_image_tested=False, gpu_inference=False,
                nvme_measured=False, origin_verified=False, **source, **result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vllm-root", type=Path, required=True)
    print(json.dumps(measure(parser.parse_args().vllm_root), indent=2, allow_nan=False))
