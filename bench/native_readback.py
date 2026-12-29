"""Standalone source entry point for the packaged native readback check."""
import argparse
import json

from kvshadow.engine import fingerprint as fingerprint
from kvshadow.readback import verify as verify
from kvshadow.readback import verify_hook as verify_hook

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expect-sha256", required=True, help="expected offload source fingerprint")
    parser.add_argument("--vllm-root", help="absolute source root if not installed in this Python")
    args = parser.parse_args()
    print(json.dumps(verify(args.expect_sha256, source=args.vllm_root), allow_nan=False))
