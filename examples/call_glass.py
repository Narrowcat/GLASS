"""Call GLASS from any project's Python environment, without importing GLASS."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--glass-python", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--backend", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()
    request = {
        "api_version": "1", "input_root": str(args.input.resolve()),
        "output_dir": str(args.out.resolve()), "backend": args.backend,
        "options": {"timeout_seconds": 1800},
    }
    completed = subprocess.run(
        [str(args.glass_python.resolve()), "-m", "glass.agent_cli", "run", "--request", "-"],
        input=json.dumps(request), capture_output=True, text=True, encoding="utf-8", check=False,
    )
    try:
        job = json.loads(completed.stdout)
    except json.JSONDecodeError:
        print("GLASS could not start: " + completed.stderr, file=sys.stderr)
        return 1
    print(json.dumps(job, indent=2))
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
