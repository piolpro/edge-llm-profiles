import argparse
import json
import sys
from .core import PROFILES, markdown_table, recommend


def main(argv=None):
    parser = argparse.ArgumentParser(prog="edge-llm-profiles")
    sub = parser.add_subparsers(dest="command", required=True)
    rec = sub.add_parser("recommend")
    rec.add_argument("--vram", type=float, required=True)
    rec.add_argument("--ram", type=float)
    rec.add_argument("--context", type=int, default=8192)
    rec.add_argument("--json", action="store_true")
    sub.add_parser("list")
    args = parser.parse_args(argv)
    if args.command == "list":
        print(json.dumps(PROFILES, indent=2))
    else:
        rows = recommend(args.vram, args.ram, args.context)
        print(json.dumps(rows, indent=2) if args.json else markdown_table(rows))
    return 0

if __name__ == "__main__":
    sys.exit(main())
