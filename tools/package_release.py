"""Build a deterministic, source-only installer without local data or environment files."""
import argparse
import gzip
import hashlib
import io
from pathlib import Path
import sys
import tarfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from manage import BASE, VERSION, payload  # noqa: E402


def package(folder):
    name = f"kv-shadow-{VERSION}"
    paths = [*payload(BASE), Path("docs/install.md"), Path("examples/kv-tier.json.in"),
             Path("examples/nexus-asset.example.json.in")]
    blob = {}
    for path in paths:
        p = BASE / path
        if p.is_symlink() or p.resolve() != p:
            raise ValueError(f"refusing linked source {path}")
        blob[str(path)] = p.read_bytes()
    blob["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(b).hexdigest()}  {path}\n" for path, b in sorted(blob.items())
    ).encode()
    folder.mkdir(exist_ok=True, parents=True)
    dest = folder / (name + ".tar.gz")
    with dest.open("wb") as output, gzip.GzipFile(filename="", mode="wb", fileobj=output,
                                                   mtime=0) as stream:
        with tarfile.open(fileobj=stream, mode="w") as tar:
            for path, b in sorted(blob.items()):
                info = tarfile.TarInfo(f"{name}/{path}")
                info.mode = 0o755 if path.endswith(".sh") or path == "kv-shadow" else 0o644
                info.size = len(b)
                tar.addfile(info, io.BytesIO(b))
    digest = hashlib.sha256(dest.read_bytes()).hexdigest()
    dest.with_suffix(".gz.sha256").write_text(f"{digest}  {dest.name}\n")
    return digest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(package(parser.parse_args().folder))
