"""Run validation with network and original research paths explicitly denied."""

import argparse
import json
import os
from pathlib import Path
import runpy
import sys
import time

from runtime import ROOT


def guard(event, args):
    if event == "socket.connect":
        raise PermissionError("Offline validation forbids network connections")
    if event in ("open", "os.listdir", "os.scandir") and args:
        filename = args[0]
        if isinstance(filename, (str, bytes, os.PathLike)):
            path = Path(os.fsdecode(filename)).absolute()
            prohibited = (ROOT.parent / "results",
                          ROOT.parent.parent / "2026-07-27_probes",
                          Path("/scratch"), Path.home() / "Downloads")
            if any(path == prefix or prefix in path.parents for prefix in prohibited):
                raise PermissionError(f"Validation accessed an original research path: {path}")


def invoke(script, arguments=()):
    sys.argv = [str(ROOT / script), *map(str, arguments)]
    try:
        runpy.run_path(str(ROOT / script), run_name="__main__")
    except SystemExit as result:
        if result.code not in (None, 0):
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    started = time.monotonic()
    sys.addaudithook(guard)
    invoke("check.py")
    invoke("prepare_datasets.py")
    invoke("reproduce.py", ("--dataset", "D2", "--p", "1", "--repeats", "3",
                          "--methods", "OLS", "Ada-P", "AdaSSP", "DPrivLib", "BinAgg", "Chen",
                          "Naive-L", "Naive-G", "--output", ROOT / "reports/isolation-smoke"))
    if args.replay:
        invoke("replay.py", ("--all-predictions",))
    result = dict(status="passed", offline=True, original_research_paths_denied=True,
                  full_prediction_replay=args.replay, seconds=time.monotonic() - started)
    (ROOT / "reports/isolation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
