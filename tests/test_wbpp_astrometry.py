import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from glass.wbpp_astrometry import write_fits_wcs


@pytest.mark.parametrize("rgb", (False, True))
def test_wcs_export_preserves_pixel_bits_and_verifies_held_out_distortion(tmp_path, rgb):
    width, height = 233, 119
    image = np.arange(width * height, dtype=np.float64).reshape(height, width) * 1e-6
    if rgb:
        image = np.stack((image / 2, image, image * 2))
    original, saved = tmp_path / "master.fits", tmp_path / "solved.fits"
    fits.writeto(original, image)
    old_file = original.read_bytes()

    true_wcs = WCS(naxis=2)
    true_wcs.wcs.crpix = (117, 60)
    true_wcs.wcs.crval = (359.97, -28.0)
    true_wcs.wcs.ctype = ("RA---TAN", "DEC--TAN")
    true_wcs.wcs.cd = [[-0.0004, 0.00015], [0.00015, 0.0004]]

    def sky(x, y):
        # A localized distortion cannot be represented by the affine or SIP fits.
        shift = 1.3 * np.exp(-((x - 78) / 12) ** 2 - ((y - 47) / 13) ** 2)
        return true_wcs.pixel_to_world_values(x + shift, y - shift)

    def grid(steps, offset):
        axis = (np.arange(steps) + offset) / (steps - 1 + 2 * offset)
        x, y = np.meshgrid(axis * (width - 1), axis * (height - 1))
        return np.column_stack((x.ravel(), y.ravel(), *sky(x.ravel(), y.ravel()))).tolist()

    result = write_fits_wcs(original, saved, {"fit": grid(41, 0), "verify": grid(48, 0.5), "observation": {}})
    assert result["max_error_px"] <= 0.1
    assert result["projection"] == "TAN with distortion tables"
    assert original.read_bytes() == old_file
    with fits.open(saved, checksum=True) as hdus:
        assert hdus[0].data.dtype.itemsize == 8
        np.testing.assert_array_equal(hdus[0].data, image)
        wcs = WCS(hdus[0].header, fobj=hdus, naxis=[1, 2])
        assert wcs.has_celestial and (wcs.det2im1 if rgb else wcs.cpdis1) is not None
        np.testing.assert_allclose(wcs.pixel_to_world_values(117, 59), sky(117, 59), rtol=0, atol=4e-5)
