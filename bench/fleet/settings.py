"""Local lab settings. Run from the directory containing fleet.toml."""

import re
from pathlib import Path

import tomllib

config = tomllib.loads(Path("fleet.toml").read_text())
root = Path(config["workdir"])
if not root.is_absolute() or any(
    len(config[k]) != 4 or len(set(config[k])) != 4 for k in ("hosts", "ssh")
):
    raise ValueError("Expected one private workdir and four distinct hosts")
for key in ("candidate_sha256", "control_sha256"):
    if not re.fullmatch("[a-f0-9]{64}", config[key]):
        raise ValueError(key)
if any(not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_@.-]*", host) for host in config["ssh"]):
    raise ValueError("Invalid SSH alias")
for option in config["extra_args"]:
    if option.startswith("-") and option not in ("--draft-head4", "--draft-markov8", "--setenv"):
        raise ValueError("Use explicit candidate flags only")
if not __debug__:
    raise SystemExit("Do not use optimized Python for A/B comparisons")
