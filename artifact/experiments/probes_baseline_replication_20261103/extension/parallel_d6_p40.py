"""One-repeat execution adapter for the unchanged registered D6 worker."""

import argparse
import builtins
import json

import d6_p40_baselines as frozen


def run_repeat(repeat):
    if repeat not in builtins.range(100):
        raise ValueError("Repeat must be in 0..99")
    registered = frozen.manifest()
    if json.loads((frozen.OUTPUT / "protocol.json").read_text()) != registered:
        raise ValueError("Follow-up protocol changed")

    def selected_range(*arguments):
        if arguments == (repeat % 5, 100, 5):
            return (repeat,)
        return builtins.range(*arguments)

    previous_range = frozen.__dict__.get("range")
    frozen.range = selected_range
    try:
        frozen.run_worker(repeat % 5)
    except RuntimeError as error:
        if str(error) != "Another runner holds this output lock":
            raise
        print(f"repeat={repeat} already owned by another worker; skipped", flush=True)
        return "owned"
    finally:
        if previous_range is None:
            del frozen.range
        else:
            frozen.range = previous_range
    return "finished"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, required=True)
    args = parser.parse_args()
    print(run_repeat(args.repeat), flush=True)


if __name__ == "__main__":
    main()