"""Create read-only-source real-data crops for bounded-memory interface validation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from astropy.io import fits
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--side", type=int, default=512)
    args = parser.parse_args()
    source, target = args.input.resolve(), args.out.resolve()
    if source.is_relative_to(target) or target.is_relative_to(source):
        raise ValueError("Source and output must be disjoint.")
    target.mkdir(parents=True, exist_ok=False)
    rows = []
    for path in sorted(source.rglob("*")):
        if path.suffix.lower() not in (".fit", ".fits", ".fts"):
            continue
        with fits.open(path, memmap=False) as hdus:
            header = hdus[0].header.copy()
            height, width = header["NAXIS2"], header["NAXIS1"]
            side = min(args.side, height, width)
            y0, x0 = (height-side)//2, (width-side)//2
            data = np.array(hdus[0].section[y0:y0+side, x0:x0+side], copy=True)
        for key, shift in (("CRPIX1", x0), ("CRPIX2", y0)):
            if key in header:
                header[key] -= shift
        destination = target / path.relative_to(source)
        destination.parent.mkdir(parents=True, exist_ok=True)
        fits.PrimaryHDU(data, header=header).writeto(destination)
        rows.append({"source": str(path), "crop": str(destination),
                     "box_xywh": [x0, y0, side, side], "dtype": str(data.dtype)})
    (target / "crop_lineage.json").write_text(json.dumps({
        "scope": "center crops; not a full-frame benchmark", "frames": rows,
    }, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({"frames": len(rows), "side": args.side, "out": str(target)}))


if __name__ == "__main__":
    main()
