"""Resume one frozen extension configuration in an independent CPU worker."""

import argparse
import json
from pathlib import Path

from run_extension import (
    D6_FILE, atomic_json, digest, load_d6, method_seed, output_lock,
    prepare_d6, read_repeat, run_repeat, source_manifest,
)


ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC = ROOT / "extension/production_synthetic"
D6 = ROOT / "extension/production_d6"


def shard_config(index):
    if not 0 <= index < 25:
        raise ValueError("Shard index must be between 0 and 24")
    directory = SYNTHETIC if index < 13 else D6
    protocol = json.loads((directory / "protocol.json").read_text())
    config = protocol["configs"][index if index < 13 else index - 13]
    if protocol["mode"] != "production" or protocol["repeats"] != 100:
        raise ValueError("Expected frozen 100-repeat production protocol")
    if len(protocol["configs"]) != (13 if index < 13 else 12):
        raise ValueError("Unexpected configuration count")
    if config["dataset"] != ("synthetic" if index < 13 else "d6"):
        raise ValueError("Unexpected dataset ordering")
    return directory, protocol, config


def run_shard(index):
    directory, protocol, config = shard_config(index)
    dataset = config["dataset"]
    data_path = ROOT / "extension/data/covtype.data.gz" if dataset == "d6" else None
    if source_manifest(dataset, data_path) != protocol["sources"]:
        raise ValueError("Frozen source/data hashes have changed")
    fingerprint = digest(protocol)
    lockfile = directory / (".shard-" + digest(config)[:16] + ".lock")
    with output_lock(lockfile):
        # A previous worker may have finished while this one waited for Slurm.
        paths = [directory / f"repeat-{digest(config)[:16]}-{repeat:04d}.json"
                 for repeat in range(100)]
        missing = []
        for repeat, path in enumerate(paths):
            if path.exists():
                read_repeat(path, fingerprint, config, repeat)
            else:
                missing.append((repeat, path))
        prepared = None
        if missing and dataset == "d6":
            features, response = load_d6(data_path)
            if len(response) != config["n_total"]:
                raise ValueError("D6 dataset size changed")
            prepared = prepare_d6(features, response, config["dimension"])
        for repeat, path in missing:
            record = run_repeat(config, repeat, fingerprint, prepared)
            record["record_sha256"] = digest(record)
            atomic_json(path, record)
            print(f"shard={index} p={config['dimension']} eps={config['epsilon']} "
                  f"repeat={repeat} successes={sum(row['status'] == 'success' for row in record['rows'])}",
                  flush=True)
    if source_manifest(dataset, data_path) != protocol["sources"]:
        raise ValueError("Frozen source/data hashes changed during shard")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=int)
    run_shard(parser.parse_args().index)