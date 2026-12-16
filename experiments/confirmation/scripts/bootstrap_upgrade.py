"""Load and verify the fixed RCSR source used by upgrade experiments."""
from __future__ import annotations

from hashlib import sha1
import json
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]


def activate_upstream(root=None, *, verify=True):
    upstream = Path(root or os.environ.get("RCSR_REPO_ROOT", ROOT.parent / "RCSR-RHCR")).resolve()
    manifest = json.loads((ROOT / "config/upstream-rcsr.json").read_text(encoding="utf-8"))
    if verify:
        errors = []
        for relative, expected in manifest["git_blob_sha1"].items():
            path = upstream / relative
            if not path.is_file():
                errors.append(f"missing {relative}")
                continue
            data = path.read_bytes()
            actual = sha1(b"blob " + str(len(data)).encode("ascii") + b"\0" + data).hexdigest()
            if actual != expected:
                errors.append(f"changed {relative}")
        if errors:
            raise RuntimeError("RCSR source differs from frozen revision " + manifest["revision"] +
                               ": " + "; ".join(errors[:5]) +
                               ". Set RCSR_REPO_ROOT to a clean checkout of that revision.")
    for path in (ROOT / "src", upstream / "src", upstream / "experiments/simulator/src"):
        value = str(path)
        if value not in sys.path:
            sys.path.insert(0, value)
    return upstream, manifest


if __name__ == "__main__":
    path, manifest = activate_upstream()
    print(f"Verified RCSR {manifest['revision']} at {path}")
