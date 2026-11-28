"""Reproduce MSVC merged sincos constants from mathematics, for independent CUDA PSF.

192-bit phase reduction stores floor(2**(biased_exponent-883)/(2*pi)) mod 2**192.
512 phase knots store cos residual, power-of-two cos head, sin head, and sin
residual truncated toward zero to 24 significant binary digits. No native
binary, PCL installation, or third-party Python package is read or required.
"""

from decimal import Decimal as D, localcontext
import argparse
import math
import struct
import pathlib

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--output",
    type=pathlib.Path,
    default=pathlib.Path(__file__).resolve().parents[1] / "cpp/include/wbpp_psf_sincos_tables.cuh",
)
output = parser.parse_args().output
with localcontext() as ctx:
    ctx.prec = 500
    s = D(0)
    m = 1
    series_term = 13591409
    k = 6
    x = 1
    for i in range(40):
        if i:
            m = m * (k * k * k - 16 * k) // (i * i * i)
            series_term += 545140134
            x *= -262537412640768000
            k += 12
        s += D(m * series_term) / D(x)
    pi = D(426880) * D(10005).sqrt() / s
    red = []
    for e in range(2048):
        v = int((D(2) ** (e - 883)) / (2 * pi)) % (1 << 192)
        red.append([v >> 128, (v >> 64) & ((1 << 64) - 1), v & ((1 << 64) - 1)])

    def sincos(x):
        a = D(1)
        ss = D(0)
        cc = D(0)
        n = 0
        for n in range(100):
            if n:
                a = -a * x * x / D((2 * n - 1) * (2 * n))
            cc += a
            ss += a * x / D(2 * n + 1)
        return ss, cc

    phase = []
    for i in range(512):
        q, j = divmod(i, 128)
        sn, cs = sincos(2 * pi * D(j) / D(512))
        if q == 1:
            sn, cs = cs, -sn
        elif q == 2:
            sn, cs = -sn, -cs
        elif q == 3:
            sn, cs = -cs, sn
        if j == 0:
            sn, cs = [(D(0), D(1)), (D(1), D(0)), (D(0), D(-1)), (D(-1), D(0))][q]
        sinhi = float(sn)
        sinlo = float(sn - D.from_float(sinhi))
        sinlo = struct.unpack(
            "<d",
            struct.pack("<Q", struct.unpack("<Q", struct.pack("<d", sinlo))[0] & ~((1 << 29) - 1)),
        )[0]
        m, e = math.frexp(float(cs))
        coshi = math.ldexp(round(m * 2), e - 1)
        coslo = float(cs - D.from_float(coshi))
        phase.append([coslo, coshi, sinhi, sinlo])
    with output.open("w", encoding="ascii", newline="\n") as f:
        f.write("// Mathematical constants generated without installed native software.\n")
        f.write("GLASS_PSF_SC_TABLE uint64_t reduction[1000][3]={\n")
        for v in red[1047:2047]:
            f.write("{" + ",".join(f"0x{x:016x}ULL" for x in v) + "},\n")
        f.write("};\nGLASS_PSF_SC_TABLE double phase[512][4]={\n")
        for v in phase:
            f.write("{" + ",".join(x.hex() for x in v) + "},\n")
        f.write("};\n")
