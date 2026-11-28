"""Generate split atan(j/256) constants without native software dependencies.

The audited UCRT table truncates each exact arctangent to 74 significant binary
bits before splitting a 21-significant-bit head and binary64 tail. Python's
standard-library Decimal provides the required precision.
"""

import argparse
import math
import struct
from decimal import Decimal, localcontext
from pathlib import Path


def bits(value: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", value))[0]


def value(bits_value: int) -> float:
    return struct.unpack("<d", struct.pack("<Q", bits_value))[0]


def generate_rows() -> list[tuple[float, float]]:
    rows = []
    with localcontext() as context:
        context.prec = 180
        for j in range(16, 257):
            x = Decimal(j) / 256
            # Two half-angle transforms make the alternating Taylor series fast.
            for _ in range(2):
                x = x / (1 + (1 + x * x).sqrt())
            square = x * x
            term = x
            total = x
            for k in range(1, 160):
                term = -term * square
                total += term / (2 * k + 1)
            angle = total * 4
            exponent = math.frexp(float(angle))[1]
            quantum = Decimal(2) ** (exponent - 74)
            angle = (angle // quantum) * quantum
            high = value(bits(float(angle)) & 0xFFFFFFFF00000000)
            low = float(angle - Decimal.from_float(high))
            rows.append((high, low))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "cpp/include/wbpp_psf_atan2_tables.cuh",
    )
    output = parser.parse_args().output
    with output.open("w", encoding="ascii", newline="\n") as stream:
        stream.write("// Split arctangent constants independently generated with Decimal.\n")
        stream.write("GLASS_PSF_ATAN_TABLE double atan_knots[241][2] = {\n")
        for row in generate_rows():
            stream.write("    {" + ", ".join(item.hex() for item in row) + "},\n")
        stream.write("};\n")


if __name__ == "__main__":
    main()
