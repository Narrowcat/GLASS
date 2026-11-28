"""Generate standalone AVX2-compatible PSF vector log/exp math tables.

Only Python's standard library is used. The tables are derived from logarithms
and powers of two, including the audited head/tail splitting rules. No native
library, executable, PixInsight installation, or previously captured table is
read during generation.
"""

import argparse
import math
from decimal import Decimal, localcontext
from pathlib import Path


def generate_tables() -> list[tuple[str, list]]:
    with localcontext() as context:
        context.prec = 180
        ln2 = Decimal(2).ln()
        log_fast = []
        for n in range(512, 1025):
            base = 512 if n <= 724 else 1024
            result = float((Decimal(base) / n).ln())
            log_fast.append(-0.0 if n == 512 else result)
        exp_fast = [float((ln2 * j / 1024).exp()) for j in range(1024)]
        log_slow = []
        for j in range(65):
            reciprocal = Decimal(round(Decimal(64) * 2048 / (64 + j))) / 2048
            angle = -reciprocal.ln()
            high = low = 0.0
            if j:
                exponent = math.frexp(float(angle))[1] - 1
                quantum = Decimal(2) ** (-43 - exponent)
                high = float((angle / quantum).to_integral_value() * quantum)
                low = float(angle - Decimal.from_float(high))
            log_slow.append([float(reciprocal), high, low])
        exp_slow = []
        for j in range(64):
            result = (ln2 * j / 64).exp()
            high = float(result)
            low = float((result - Decimal.from_float(high)) / Decimal.from_float(high))
            exp_slow.append([high, low])
    return [
        ('vector_log_knots', log_fast),
        ('vector_exp_knots', exp_fast),
        ('vector_log_slow_knots', log_slow),
        ('vector_exp_slow_knots', exp_slow),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--output', type=Path,
        default=Path(__file__).with_name('wbpp_psf_variable_vector_tables.cuh'),
    )
    output = parser.parse_args().output
    with output.open('w', encoding='ascii', newline='\n') as stream:
        for name, data in generate_tables():
            nested = isinstance(data[0], list)
            shape = f'[{len(data)}]' + (f'[{len(data[0])}]' if nested else '')
            stream.write(f'GLASS_PSF_VECTOR_TABLE double {name}{shape} = {{\n')
            for row in data:
                line = ' {' + ', '.join(v.hex() for v in row) + '}' if nested else ' ' + row.hex()
                stream.write(line + ',\n')
            stream.write('};\n')


if __name__ == '__main__':
    main()
