from __future__ import annotations

import numpy as np


BAYER_PATTERNS = ("RGGB", "BGGR", "GRBG", "GBRG", "GRGB", "GBGR", "RGBG", "BGRG")


def passthrough_mono(data: np.ndarray) -> np.ndarray:
    return np.asarray(data)


def shift_bayer_pattern(pattern: str, x: int, y: int) -> str:
    """Express the sensor's 2x2 tile at a new image origin."""
    if pattern not in BAYER_PATTERNS:
        raise ValueError(f"Unsupported Bayer pattern: {pattern!r}")
    return "".join(pattern[((row + y) % 2) * 2 + (column + x) % 2]
                   for row in range(2) for column in range(2))


def bilinear_plane(padded: np.ndarray, pattern: str, channel: str, out: np.ndarray) -> None:
    """Interpolate a plane from a one-pixel, reflection-padded Bayer mosaic.

    Write into admitted storage. The four strided output slices preserve
    measured samples, including both green positions in the Bayer tile.
    """
    if pattern not in BAYER_PATTERNS or channel not in ("R", "G", "B"):
        raise ValueError("Bilinear debayering requires a supported Bayer tile and RGB channel")
    if out.ndim != 2 or min(out.shape) < 2 or padded.shape != tuple(n + 2 for n in out.shape):
        raise ValueError("Debayering requires a reflection-padded two-dimensional mosaic")
    for row in range(2):
        for column in range(2):
            dst = out[row::2, column::2]
            if pattern[2 * row + column] == channel:
                dst[...] = padded[row + 1:-1:2, column + 1:-1:2]
                continue
            height, width = dst.shape
            dst.fill(0)
            neighbors = 0
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if pattern[2 * ((row + dy) % 2) + (column + dx) % 2] == channel:
                        sy, sx = row + dy + 1, column + dx + 1
                        np.add(dst, padded[sy:sy + 2 * height:2, sx:sx + 2 * width:2], out=dst)
                        neighbors += 1
            dst /= neighbors


def superpixel_plane(mosaic: np.ndarray, pattern: str, channel: str, out: np.ndarray) -> None:
    """One output sample for every complete Bayer tile."""
    height, width = out.shape
    if pattern not in BAYER_PATTERNS or out.shape != (mosaic.shape[0] // 2, mosaic.shape[1] // 2):
        raise ValueError("SuperPixel output must match the complete Bayer tiles")
    if channel not in "RGB":
        raise ValueError("Unknown output color")
    sites = [divmod(index, 2) for index, color in enumerate(pattern) if color == channel]
    first_y, first_x = sites[0]
    out[...] = mosaic[first_y:first_y + 2 * height:2, first_x:first_x + 2 * width:2]
    if len(sites) == 2:
        y, x = sites[1]
        out += mosaic[y:y + 2 * height:2, x:x + 2 * width:2]
        out *= np.float32(0.5)


_DIRECTIONS = ((-1, 0), (0, 1), (1, 0), (0, -1), (-1, 1), (1, 1), (1, -1), (-1, -1))
_CARDINAL_STENCIL = ((-1, 0), (0, -1), (0, 1), (1, 0))
_CORNER_STENCIL = ((-1, -1), (-1, 1), (1, -1), (1, 1))


def _gradient_terms(dy, dx, green):
    terms = [((dy, dx), (-dy, -dx), 1), ((dy * 2, dx * 2), (0, 0), 1)]
    if not (dy and dx):
        for sign in (-1, 1):
            sy, sx = sign * dx, -sign * dy
            terms.extend([((dy + sy, dx + sx), (-dy + sy, -dx + sx), 0.5),
                          ((2 * dy + sy, 2 * dx + sx), (sy, sx), 0.5)])
    elif green:
        terms.extend([((2 * dy, dx), (0, -dx), 1), ((dy, 2 * dx), (-dy, 0), 1)])
    else:
        # The WBPP VNG stencil gives the lower, horizontally offset green
        # difference its full weight. The other three green pairs are half-weighted.
        terms.extend([((dy, 0), (0, -dx), 0.5), ((0, dx), (-dy, 0), 0.5),
                      ((2 * dy, dx), (dy, 0), 0.5), ((dy, 2 * dx), (0, dx), 1 if dy > 0 else 0.5)])
    return terms


def _directional_samples(color_at, center_color, output_color, dy, dx):
    if color_at(dy, dx) == output_color:
        return ((dy, dx),)
    if output_color == center_color:
        return ((0, 0), (2 * dy, 2 * dx))
    for neighbors in (_CARDINAL_STENCIL, _CORNER_STENCIL):
        positions = tuple((dy + sy, dx + sx) for sy, sx in neighbors
                          if color_at(dy + sy, dx + sx) == output_color)
        if positions:
            return positions
    raise ValueError("The selected Bayer tile cannot supply a directional color")


def copy_interpolation_border(out: np.ndarray, margin: int) -> None:
    """Extend the nearest complete interpolation to the image edges."""
    out[:, :margin] = out[:, margin:margin + 1]
    out[:, -margin:] = out[:, -margin - 1:-margin]
    out[:margin] = out[margin:margin + 1]
    out[-margin:] = out[-margin - 1:-margin]


def vng_planes(padded: np.ndarray, pattern: str, outputs: dict[str, np.ndarray]) -> None:
    """Recover color differences along the low-gradient directions of each Bayer site."""
    shape = outputs["G"].shape
    if pattern not in BAYER_PATTERNS or min(shape) < 5 or padded.shape != tuple(d + 4 for d in shape):
        raise ValueError("VNG requires a complete 5x5 neighborhood and a two-pixel input margin")
    for phase_y, phase_x in np.ndindex(2, 2):
        def color_at(y, x):
            return pattern[2 * ((phase_y + y) % 2) + (phase_x + x) % 2]

        center_color = color_at(0, 0)
        planes = {channel: out[phase_y::2, phase_x::2] for channel, out in outputs.items()}
        height, width = planes["G"].shape
        for top in range(0, height, 32):
            bottom = min(top + 32, height)
            first = phase_y + 2 * top
            block = padded[first:first + 2 * (bottom - top) + 3].astype(np.float64, copy=False)

            def samples(y, x):
                y0, x0 = 2 + y, phase_x + 2 + x
                return block[y0:y0 + (bottom - top) * 2:2, x0:x0 + width * 2:2]

            center = samples(0, 0)
            gradients = []
            for dy, dx in _DIRECTIONS:
                gradient = np.zeros_like(center)
                for source, target, weight in _gradient_terms(dy, dx, center_color == "G"):
                    if color_at(*source) == color_at(*target):
                        gradient += np.abs(samples(*source) - samples(*target)) * weight
                gradients.append(gradient)
            minimum = np.minimum.reduce(gradients)
            threshold = 1.5 * minimum + 0.5 * (np.maximum.reduce(gradients) - minimum) + 1e-10
            selected = [value <= threshold for value in gradients]
            count = np.sum(selected, axis=0)

            needed = (*outputs, center_color) if center_color not in outputs else tuple(outputs)
            sums = {channel: np.zeros_like(center) for channel in needed}
            for direction, use in zip(_DIRECTIONS, selected, strict=True):
                for channel in needed:
                    positions = _directional_samples(color_at, center_color, channel, *direction)
                    estimate = sum(samples(*site) for site in positions) / len(positions)
                    sums[channel] += np.where(use, estimate, 0)
            for channel, plane in planes.items():
                plane[top:bottom] = (center if channel == center_color else
                                     np.clip(center + (sums[channel] - sums[center_color]) / count, 0, 1))
    for out in outputs.values():
        copy_interpolation_border(out, 2)

