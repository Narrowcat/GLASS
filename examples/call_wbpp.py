"""Invoke native-assisted WBPP from another project's Python environment."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--glass-python", type=Path, required=True)
    parser.add_argument("--request", type=Path, required=True)
    args = parser.parse_args()
    request = json.loads(args.request.read_text(encoding="utf-8-sig"))
    completed = subprocess.run(
        [str(args.glass_python.resolve()), "-I", "-m", "glass.agent_cli",
         "wbpp-run", "--request", "-"],
        input=json.dumps(request), capture_output=True, text=True,
        encoding="utf-8", check=False,
    )
    try:
        result = json.loads(completed.stdout)
    except json.JSONDecodeError:
        print("GLASS could not start: " + completed.stderr, file=sys.stderr)
        return completed.returncode or 1
    print(json.dumps(result, indent=2))
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
