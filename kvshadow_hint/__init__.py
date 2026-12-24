"""Independent vLLM import name for engines already using a kvshadow.py writer."""
from pathlib import Path

# Do not import the site writer as a package. Resolve relative modules only
# from this release's own immutable code directory.
__path__ = [str(Path(__file__).resolve().parents[1] / "kvshadow")]
