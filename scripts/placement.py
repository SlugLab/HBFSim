#!/usr/bin/env python3
"""Print the path of a placement profile. With --launch, check the pool path."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapters/vllm"))
from hbfsim_placement import HELP, PROFILES, add_argument, resolve_profile, selected  # noqa: E402


def parse(parser, argv=None):
    add_argument(parser)
    args = parser.parse_args(argv)
    try:
        args.placement = selected(args.placement)
    except ValueError as error:
        parser.error(str(error))
    return args


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--list", action="version", version=HELP, help="list placement names and aliases")
    action.add_argument("--launch", action="store_true")
    parser.add_argument("--profile")
    action.add_argument("--name", action="store_true", help="print the canonical placement name only")
    args = parse(parser)
    if not args.placement:
        parser.error("specify --placement or HBFSIM_PLACEMENT")
    if args.name:
        print(args.placement)
        return
    try:
        print(resolve_profile(args.placement, args.profile, launch=args.launch))
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
