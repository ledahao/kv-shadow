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
if config.get("protocol", "short-v2") not in ("short-v2", "long-v3", "agent-v1"):
    raise ValueError("Unknown protocol")
if config.get("protocol") in ("long-v3", "agent-v1"):
    if not set(range(8000, 8006)).union({9000, 9001, 9002, 18950}).issubset(config["ports"]):
        raise ValueError("Missing business port guards")
    if (
        config["bootstrap_port"] != 18620
        or Path(config["fleet"]).resolve().parent != root.resolve()
    ):
        raise ValueError("Expected dedicated fleet file and engine bootstrap port")
    import hashlib

    fleet = Path(config["fleet"]).read_bytes()
    if hashlib.sha256(fleet).hexdigest() != config["fleet_sha256"]:
        raise ValueError("Fleet file mismatch")
    keys = set(re.findall(rb"^([A-Z0-9_]+)=[^\s#]+", fleet, re.M))
    if b"GID_INDEX" not in keys or any(
        f"RANK{i}_{k}".encode() not in keys
        for i in range(4)
        for k in ("WEIGHTS", "HASHMAP", "ENGRAM", "HOSTNAME")
    ):
        raise ValueError("Incomplete fleet or engine data paths")
if not __debug__:
    raise SystemExit("Do not use optimized Python for A/B comparisons")
