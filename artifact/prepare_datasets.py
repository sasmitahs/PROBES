"""Download missing public inputs and materialize the original deterministic snapshots."""

import argparse
import json

from runtime import ROOT, configure

configure()
import prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=tuple(prepare.DATASETS))
    args = parser.parse_args()
    reports = {}
    for identifier in ([args.dataset] if args.dataset else prepare.DATASETS):
        reports[identifier] = prepare.prepare(identifier)
    destination = ROOT / "reports"
    destination.mkdir(exist_ok=True)
    name = f"datasets_{args.dataset}.json" if args.dataset else "datasets.json"
    (destination / name).write_text(json.dumps(reports, indent=2) + "\n")
    print("Prepared:", ", ".join(reports))


if __name__ == "__main__":
    main()
