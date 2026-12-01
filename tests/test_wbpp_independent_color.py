from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from glass.cpu.debayer import BAYER_PATTERNS, bilinear_plane
from glass.wbpp_independent_color import publish_rgb


@pytest.mark.parametrize("pattern", BAYER_PATTERNS)
def test_bilinear_bayer_preserves_measured_colors_at_odd_edges(pattern):
    expected = {"R": 7, "G": 13, "B": 23}
    mosaic = np.empty((5, 7), dtype=np.float32)
    for index, site in enumerate(pattern):
        mosaic[index // 2::2, index % 2::2] = expected[site]
    padded = np.pad(mosaic, 1, mode="reflect")
    for channel in "RGB":
        plane = np.empty_like(mosaic)
        bilinear_plane(padded, pattern, channel, plane)
        np.testing.assert_array_equal(plane, expected[channel])


def test_exported_rgb_matches_separate_planes_in_channel_order(tmp_path):
    (tmp_path / "integration").mkdir()
    planes = {channel: np.full((3, 5), i / 8, dtype=np.float32) for i, channel in enumerate("RGB", 1)}
    channels = {}
    for channel, pixels in planes.items():
        path = tmp_path / (channel + ".npy")
        np.save(path, pixels)
        channels[channel] = {"outputs": {"pixels": str(path)}}
    result = {"cfa": {"output": "both"}, "color_channels": channels, "outputs": {}, "primary_output": "pixels"}
    publish_rgb(result, tmp_path)
    outputs = result["outputs"]
    expected = np.stack(tuple(planes.values()))
    np.testing.assert_array_equal(np.load(outputs["pixels"]), expected)
    with fits.open(outputs["rgb_fits"]) as hdus:
        np.testing.assert_array_equal(hdus[0].data, expected)
        assert hdus[0].header["CTYPE3"] == "RGB"
    assert {key for key in outputs if Path(outputs[key]).suffix == ".npy"} == {
        "pixels", "r_pixels", "g_pixels", "b_pixels",
    }
