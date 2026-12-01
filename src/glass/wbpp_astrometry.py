"""Write a portable FITS WCS from the host ImageSolver's measured transform."""
from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np
from astropy.coordinates import angular_separation
from astropy.io import fits
from astropy.wcs import DistortionLookupTable, Sip, WCS


MAX_FITS_WCS_ERROR_PX = 0.1


def _samples(value, width, height):
    rows = np.asarray(value, dtype=np.float64)
    if (rows.ndim != 2 or rows.shape[1] != 4 or not 25 <= len(rows) <= 4096
            or not np.isfinite(rows).all()):
        raise ValueError("ImageSolver supplied invalid WCS samples")
    x, y, ra, dec = rows.T
    if ((x < 0) | (y < 0) | (x > width - 1) | (y > height - 1) | (abs(dec) > 90)).any():
        raise ValueError("ImageSolver supplied WCS samples outside the image or sky")
    return x, y, ra, dec


def _error(wcs, samples):
    x, y, ra, dec = samples
    actual = np.deg2rad(wcs.pixel_to_world_values(x, y))
    angle = np.rad2deg(angular_separation(*actual, np.deg2rad(ra), np.deg2rad(dec)))
    scale = np.linalg.svd(wcs.pixel_scale_matrix, compute_uv=False)[-1]
    return float(np.max(angle)), float(np.max(angle) / scale) if scale > 0 else float("inf")


def _fit(train, check, reference_system):
    x, y, ra, dec = train
    center = np.array([(x.max() + x.min()) / 2, (y.max() + y.min()) / 2])
    half_size = np.array([(x.max() - x.min()) / 2, (y.max() - y.min()) / 2])
    if (half_size <= 0).any():
        raise ValueError("ImageSolver coordinates do not span the image")
    middle = np.argmin((x - center[0]) ** 2 + (y - center[1]) ** 2)
    if not np.array_equal([x[middle], y[middle]], center):
        raise ValueError("ImageSolver did not sample the center of the FITS image")

    lon, lat = np.deg2rad(ra - ra[middle]), np.deg2rad(dec)
    lat0 = np.deg2rad(dec[middle])
    denominator = np.sin(lat) * np.sin(lat0) + np.cos(lat) * np.cos(lat0) * np.cos(lon)
    if (denominator <= 0).any():
        raise ValueError("The ImageSolver field does not fit a single tangent projection")
    xi = np.cos(lat) * np.sin(lon) / denominator
    eta = (np.cos(lat0) * np.sin(lat) - np.sin(lat0) * np.cos(lat) * np.cos(lon)) / denominator
    tangent = np.rad2deg(np.column_stack((xi, eta)))
    u, v = (np.stack((x, y)) - center[:, None]) / half_size[:, None]

    for degree in (None, 3, 5, 7):
        powers = [(total - j, j) for total in range(1, (degree or 1) + 1) for j in range(total + 1)]
        matrix = np.column_stack([u ** i * v ** j for i, j in powers])
        coefficients, _, rank, _ = np.linalg.lstsq(matrix, tangent, rcond=None)
        if rank != len(powers):
            raise ValueError("ImageSolver sampled a degenerate set of image coordinates")
        wcs = WCS(naxis=2)
        wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        wcs.wcs.radesys = reference_system
        wcs.wcs.crval = [ra[middle] % 360, dec[middle]]
        wcs.wcs.crpix = center + 1
        cd = coefficients[:2].T / half_size
        wcs.wcs.cd = cd
        if degree is None:
            linear = wcs
        if degree:
            a = np.zeros((degree + 1, degree + 1))
            b = np.zeros_like(a)
            for (i, j), terms in zip(powers[2:], np.linalg.solve(cd, coefficients[2:].T).T, strict=True):
                a[i, j], b[i, j] = terms / (half_size[0] ** i * half_size[1] ** j)
            wcs.sip = Sip(a, b, None, None, wcs.wcs.crpix)
            wcs.wcs.ctype = ["RA---TAN-SIP", "DEC--TAN-SIP"]
        _, error = _error(wcs, check)
        if error <= MAX_FITS_WCS_ERROR_PX:
            return wcs, f"SIP-{degree}" if degree else "TAN"

    x_axis, y_axis = np.unique(x), np.unique(y)
    xy = x_axis.size, y_axis.size
    original_x, original_y = np.meshgrid(x_axis, y_axis)
    if not (np.array_equal(original_x.ravel(), x) and np.array_equal(original_y.ravel(), y)):
        raise ValueError("ImageSolver did not supply the FITS distortion grid in row order")
    step = tuple((2 * half_size) / (np.asarray(xy) - 1))
    predicted = linear.wcs_world2pix(ra, dec, 0)
    offsets = [np.asarray((fit - actual).reshape(y_axis.size, x_axis.size), dtype=np.float32)
               for fit, actual in zip(predicted, (x, y), strict=True)]
    reference = (float(x_axis[0] + 1), float(y_axis[0] + 1))
    linear.cpdis1, linear.cpdis2 = [DistortionLookupTable(offset, (1, 1), reference, step) for offset in offsets]
    _, error = _error(linear, check)
    if error <= MAX_FITS_WCS_ERROR_PX:
        return linear, "TAN with distortion tables"
    raise ValueError(f"The FITS WCS differs from the native solution by more than {MAX_FITS_WCS_ERROR_PX} pixel")


def write_fits_wcs(original, destination, document):
    """Export using held-out host coordinates and keep the original FITS samples."""
    original, destination = Path(original).resolve(strict=True), Path(destination).resolve()
    if original.parent != destination.parent or original == destination:
        raise ValueError("The solved FITS must be a separate product beside the GLASS export")
    temporary = None
    try:
        with fits.open(original, memmap=True) as source:
            image = source[0].data
            height, width = image.shape[-2:]
            train = _samples(document["fit"], width, height)
            check = _samples(document["verify"], width, height)
            reference_system = document.get("reference_system", "ICRS")
            if reference_system not in ("ICRS", "FK4", "FK4-NO-E", "FK5", "GAPPT"):
                raise ValueError(f"Unsupported ImageSolver celestial reference system: {reference_system}")
            wcs, projection = _fit(train, check, reference_system)
            if image.ndim == 3 and wcs.cpdis1 is not None:
                # A cube's two-dimensional lookup tables are read through the
                # detector-coordinate convention on the two spatial axes.
                wcs.det2im1, wcs.det2im2 = wcs.cpdis1, wcs.cpdis2
                wcs.cpdis1 = wcs.cpdis2 = None
            header = source[0].header.copy()
            hdu = wcs.to_fits(relax=True)
            header.extend(hdu[0].header, update=True, strip=True)
            for axis in (1, 2):
                header.remove(f"CDELT{axis}", ignore_missing=True)
                for column in (1, 2):
                    header.remove(f"PC{axis}_{column}", ignore_missing=True)
                    header[f"CD{axis}_{column}"] = float(wcs.pixel_scale_matrix[axis - 1, column - 1])
            header["ROWORDER"] = ("TOP-DOWN", "Order of pixel rows stored in the image array")
            header["WCSNAME"] = "PixInsight ImageSolver"
            for name, value in document["observation"].items():
                if name in {"DATE-OBS", "DATE-END", "TIMESYS", "RA", "DEC", "FOCALLEN", "XPIXSZ", "YPIXSZ"}:
                    header[name] = value
            with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".fits", delete=False) as stream:
                temporary = Path(stream.name)
            hdu[0] = fits.PrimaryHDU(image, header)
            hdu.update_extend()
            hdu.writeto(temporary, overwrite=True, checksum=True)
            with fits.open(temporary, memmap=True) as result:
                after = result[0].data
                try:
                    if image.shape != after.shape or image.dtype != after.dtype:
                        raise ValueError("The WCS export changed the master geometry or precision")
                    for first in range(0, height, 128):
                        lines = (..., slice(first, first + 128), slice(None))
                        if image[lines].tobytes() != after[lines].tobytes():
                            raise ValueError("The WCS export changed the master pixel bits")
                finally:
                    del after, result[0].data
            with fits.open(temporary, memmap=False) as result:
                checked = WCS(result[0].header, fobj=result, naxis=[1, 2])
                if not checked.has_celestial:
                    raise ValueError("The solved FITS has no celestial WCS")
                degrees, pixels = _error(checked, check)
                if pixels > MAX_FITS_WCS_ERROR_PX:
                    raise ValueError("Saving the FITS header exceeded the astrometric error tolerance")
                center = checked.pixel_to_world_values((width - 1) / 2, (height - 1) / 2)
        temporary.replace(destination)
        return {"path": str(destination), "center_deg": [float(value) for value in center],
                "projection": projection, "verification_samples": len(check[0]),
                "max_error_px": pixels, "max_error_arcsec": degrees * 3600}
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
