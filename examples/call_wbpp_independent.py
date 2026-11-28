"""Invoke experimental independent CUDA WBPP from another Python environment.

The caller needs only Python's standard library. GLASS runs in the separately
installed bundle environment; PixInsight is not a runtime prerequisite.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--glass-python", type=Path, required=True)
    parser.add_argument("--request", type=Path,
                        help="Absolute-path request JSON; omit to print the accepted schema")
    args = parser.parse_args()
    command = [str(args.glass_python.resolve()), "-I", "-m", "glass.agent_cli"]
    payload = None
    if args.request is None:
        command.append("wbpp-independent-schema")
    else:
        request = json.loads(args.request.read_text(encoding="utf-8-sig"))
        command.extend(["wbpp-independent-run", "--request", "-"])
        payload = json.dumps(request)
    completed = subprocess.run(command, input=payload, capture_output=True,
                               text=True, encoding="utf-8", check=False)
    try:
        result = json.loads(completed.stdout)
    except json.JSONDecodeError:
        print("GLASS could not start: " + completed.stderr, file=sys.stderr)
        return completed.returncode or 1
    print(json.dumps(result, indent=2))
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
