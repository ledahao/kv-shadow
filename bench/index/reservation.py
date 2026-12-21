"""Docker reservation guard for shared RTX hosts. Errors must block dispatch."""
import json
import subprocess as sp


def reserved():
    def docker(*args):
        return sp.check_output(["docker", *args], text=True, timeout=4)

    ids = docker("ps", "-q", "--no-trunc").split()
    if not ids:
        return False
    # Include restarting containers. Do not inspect environment values.
    fmt = "{{json .HostConfig.DeviceRequests}} {{.HostConfig.Runtime}} {{json .HostConfig.Devices}}"
    lines = docker("inspect", "--format", fmt, *ids).splitlines()
    if len(lines) != len(ids):
        raise ValueError("unstable inventory")
    for line in lines:
        devices, runtime, mounts = line.split(" ", 2)
        if json.loads(devices) or runtime == "nvidia" or "nvidia" in mounts:
            return True
    return False
