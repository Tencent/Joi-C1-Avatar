"""JOI Avatar on one GPU. The default Turbo 352p profile (h3only352) targets RTX 4090."""

import argparse
import importlib
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = {"serve": "serve_turbo", "infer": "infer_turbo", "assets": "turbo_assets"}
    parser.add_argument(
        "command",
        choices=commands,
        help="Local web service, finite clip, or model setup",
    )
    parser.epilog = "Use python run.py COMMAND --help to list its options. Set JOI_MODEL_ROOT for Turbo."
    if len(sys.argv) == 1:
        parser.print_help()
        return
    command = parser.parse_args(sys.argv[1:2]).command
    del sys.argv[1]
    options = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    options.add_argument("--model-root", type=Path)
    args, rest = options.parse_known_args()
    if args.model_root:
        os.environ["JOI_MODEL_ROOT"] = str(args.model_root.expanduser().resolve())
    sys.argv[1:] = rest
    sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))
    importlib.import_module(commands[command]).main()


if __name__ == "__main__":
    main()
