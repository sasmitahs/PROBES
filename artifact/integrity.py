"""Check the immutable packaged payload; generated reports are excluded."""

import hashlib
import json

from runtime import ROOT


def main():
    manifest = json.loads((ROOT / "provenance/payload.sha256.json").read_text())
    missing = []
    changed = []
    for filename, expected in manifest.items():
        path = ROOT / filename
        if not path.is_file():
            missing.append(filename)
            continue
        hasher = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                hasher.update(block)
        if hasher.hexdigest() != expected:
            changed.append(filename)
    result = dict(status="passed" if not missing and not changed else "failed",
                  checked=len(manifest), missing=missing, changed=changed)
    print(json.dumps(result, indent=2))
    if missing or changed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
