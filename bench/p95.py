"""End-to-end metadata lookup including input comparison, with real sparse fixtures."""

import json
import tempfile
import time
from pathlib import Path

from kvshadow.blocks import chain
from kvshadow.fast import Matcher


def main():
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as name:
        root = Path(name)
        scope = ("lab", "qwen", "agent")
        ids = list(range(131073))
        for key in chain(*scope, ids, 16):
            with (root / (key + ".kv")).open("wb") as f:
                f.truncate(1)
        start = time.perf_counter()
        matcher = Matcher([root], 259200)
        assert matcher.lib
        print("build_ms", (time.perf_counter() - start) * 1000)
        times = {"repeat": [], "fork": []}
        for kind, count in (("repeat", 200), ("fork", 200)):
            for i in range(count):
                tokens = list(range(len(ids)))
                expected = 131072
                if kind == "fork":
                    pos = 8192 + (i * 1741) % 122880
                    tokens[pos] += 123
                    expected = pos // 16 * 16
                start = time.perf_counter_ns()
                actual = matcher.match(scope, tokens, 16)
                times[kind].append((time.perf_counter_ns() - start) / 1e6)
                if actual != expected:
                    raise RuntimeError((kind, actual, expected))
        print(
            json.dumps(
                {
                    k: dict(
                        n=len(v),
                        median=sorted(v)[len(v) // 2],
                        p95=sorted(v)[(len(v) * 95 + 99) // 100 - 1],
                        worst=max(v),
                    )
                    for k, v in times.items()
                }
            )
        )


if __name__ == "__main__":
    main()
