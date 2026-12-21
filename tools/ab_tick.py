"""One timer for two private workdirs. Never retry a partial arm."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from kvshadow.comparison import compare
from kvshadow.nexus import publish


def pending(path):
    gate = json.loads((path / "gate.json").read_text())
    return gate["state"] in {
        "waiting",
        "blocked_by_workload",
        "blocked",
        "observing",
        "building",
    } and not any((path / name).exists() for name in ("summary.json", "trials.json", "nexus.json"))


def tick(base):
    short = base / "four"
    long = base / "long-v3"
    prior = compare(short, "fleet")["state"]
    first = prior != "complete"
    work = short if first else long
    lab = base / "agent-ab"
    paired = (lab / "armed").is_file() and pending(lab)
    if paired:
        if prior in ("testing", "observing") or json.loads((long / "gate.json").read_text())[
            "state"
        ] in ("testing", "observing"):
            return
        work = lab
        first = False
    if not pending(work):
        return
    if first and pending(long):
        publish(long / "gate.json", dict(state="waiting", short_run=prior, at=time.time()))
    if first and not (short / "staged").is_file():
        return
    try:
        ready = subprocess.check_output(
            [sys.executable, "-B", "node.py", "0", "check"], cwd=long, text=True, timeout=25
        ).strip()
    except (OSError, subprocess.SubprocessError):
        ready = "error"
    if paired and ready == "busy":
        for folder in (short, long):
            if pending(folder):
                publish(
                    folder / "gate.json",
                    dict(
                        state="blocked_by_workload" if folder == short else "waiting",
                        at=time.time(),
                    ),
                )
    if ready != "free":
        publish(
            work / "gate.json",
            dict(state="blocked_by_workload" if ready == "busy" else "blocked", at=time.time()),
        )
        return
    # Original coordinator rechecks all ranks for 600s and before each trial.
    script = "coord_metrics.py" if first else "coord.py"
    if not pending(work):
        return
    os.chdir(work)
    os.execve(
        sys.executable,
        [sys.executable, "-B", script],
        dict(
            os.environ,
            KV_RUN_AGENT="1" if paired else "0",
            KV_RUN_FLEET="1",
            KV_RUN_LONG="1" if not first else "0",
        ),
    )


if __name__ == "__main__":
    os.umask(0o077)
    if os.environ.get("KV_ARM_TIMER") != "1" or not __debug__:
        raise SystemExit("Disabled")
    tick(Path(sys.argv[1]).resolve())
