"""Scientific drop-integration identities and independently recorded oracles."""
from pathlib import Path
import hashlib

import numpy as np
import pytest

from glass.engine.wbpp_drizzle_integration import (
    DrizzleConfig,
    config_from_wbpp,
    integrate_drizzle_gpu,
    validate_config,
)


@pytest.mark.parametrize("field,value", [
    ("scale", True), ("scale", 0), ("scale", 5),
    ("drop_shrink", 0), ("drop_shrink", 1e-50), ("drop_shrink", float("nan")),
    ("kernel", 9), ("grid_size", 3), ("grid_size", 101),
    ("cfa_pattern", "RGG"), ("cfa_pattern", "RGGX"),
    ("cfa_channel", 0), ("origin_x", float("inf")),
])
def test_invalid_contract(field, value):
    with pytest.raises(ValueError):
        validate_config({field: value})


def test_fast_mode_preserves_explicit_selection():
    assert validate_config({"use_lut": True}).use_lut


def test_wbpp_preserves_actual_grid_assignment():
    config = config_from_wbpp({"fast": False, "gridSize": 77})
    assert config.grid_size == 16


def identity_matrices(count=3):
    return np.repeat(np.eye(3)[None], count, axis=0)


@pytest.mark.parametrize("scale,shrink", [(1, 1.0), (1, 0.9), (2, 0.9), (2, 0.5), (4, 1.0)])
def test_identity_uniform_photometry(scale, shrink):
    # Native drizzle's output units include dropShrink^2; weight maps are
    # independently normalized to their common maximum.
    images = [np.full((9, 11), value, np.float32) for value in (0.1, 0.2, 0.3)]
    result = integrate_drizzle_gpu(images, identity_matrices(), config=DrizzleConfig(scale=scale, drop_shrink=shrink))
    covered = result.weights > 0
    assert np.any(covered)
    np.testing.assert_allclose(result.pixels[covered], 0.2 * shrink * shrink, rtol=2e-7, atol=0)
    assert result.pixels.shape == (9 * scale, 11 * scale)
    assert float(result.weights.max()) == 1.0


def test_zero_samples_have_no_statistical_weight():
    images = [np.zeros((7, 8), np.float32), np.full((7, 8), 0.2, np.float32), np.full((7, 8), 0.6, np.float32)]
    result = integrate_drizzle_gpu(images, identity_matrices(), weights=[100, 3, 1], config=DrizzleConfig(drop_shrink=1))
    np.testing.assert_allclose(result.pixels, 0.3, rtol=2e-7)


def test_rejection_is_in_reference_geometry():
    images = [np.full((8, 8), value, np.float32) for value in (0.1, 0.3, 0.8)]
    masks = [np.zeros((8, 8), np.uint8) for _ in images]
    masks[2][3, 4] = 2
    result = integrate_drizzle_gpu(images, identity_matrices(), rejection_masks=masks, config=DrizzleConfig(scale=2, drop_shrink=1))
    np.testing.assert_allclose(result.pixels[6:8, 8:10], 0.2, rtol=2e-7)
    np.testing.assert_allclose(result.pixels[2:4, 2:4], 0.4, rtol=2e-7)


def test_bayer_drizzle_only_uses_matching_raw_sites():
    raw = np.empty((8, 8), np.float32)
    raw[0::2, 0::2] = 0.2
    raw[0::2, 1::2] = raw[1::2, 0::2] = 0.4
    raw[1::2, 1::2] = 0.8
    result = integrate_drizzle_gpu([raw] * 3, identity_matrices(), config=DrizzleConfig(drop_shrink=1, cfa_pattern="RGGB"))
    assert result.pixels.shape == (3, 8, 8)
    for channel, value in enumerate((0.2, 0.4, 0.8)):
        covered = result.weights[channel] > 0
        assert np.any(covered)
        np.testing.assert_allclose(result.pixels[channel][covered], value, rtol=2e-7)
        assert not np.any(result.pixels[channel][~covered])


@pytest.mark.parametrize("layout", ("grid", "quads"))
def test_tps_vertex_input_keeps_identity_footprints(layout):
    image = np.linspace(0.1, 0.4, 8 * 8, dtype=np.float32).reshape(8, 8)
    yy, xx = np.mgrid[:9, :9]
    vertices = np.stack((xx, yy), axis=-1).astype(np.float64)
    if layout == "quads":
        vertices = np.stack((vertices[1:, :-1], vertices[:-1, :-1], vertices[:-1, 1:], vertices[1:, 1:]), axis=2)
    cfg = DrizzleConfig(drop_shrink=1)
    plain = integrate_drizzle_gpu([image] * 3, identity_matrices(), config=cfg)
    transformed = integrate_drizzle_gpu([image] * 3, identity_matrices(), source_vertices=[vertices] * 3, config=cfg)
    np.testing.assert_array_equal(plain.pixels, transformed.pixels)
    np.testing.assert_array_equal(plain.weights, transformed.weights)


def test_fast_tps_uses_center_and_edge_evaluation():
    image = np.linspace(0.1, 0.4, 8 * 8, dtype=np.float32).reshape(8, 8)
    yy, xx = np.mgrid[:16, :16]
    centers = np.stack(((xx + 0.5) / 2, (yy + 0.5) / 2), axis=-1)
    edges = np.stack(((xx + 1.0) / 2, (yy + 0.5) / 2), axis=-1)
    cfg = DrizzleConfig(scale=2, use_lut=True, drop_shrink=0.75)
    plain = integrate_drizzle_gpu([image] * 3, identity_matrices(), config=cfg)
    transformed = integrate_drizzle_gpu(
        [image] * 3, identity_matrices(), source_centers=[centers] * 3,
        source_edge_centers=[edges] * 3, config=cfg,
    )
    np.testing.assert_array_equal(plain.pixels, transformed.pixels)
    np.testing.assert_array_equal(plain.weights, transformed.weights)


def test_input_pedestal_is_subtracted_before_global_normalization():
    images = [np.full((8, 8), value, np.float32) for value in (0.3, 0.4, 0.5)]
    result = integrate_drizzle_gpu(
        images, identity_matrices(), pedestals=[0.1, 0.2, 0.3],
        scales=[2, 2, 2], config=DrizzleConfig(drop_shrink=1),
    )
    np.testing.assert_allclose(result.pixels, 0.4, rtol=2e-7)


def test_native_oracle_directory_is_not_a_production_dependency():
    import inspect
    from glass.engine import wbpp_drizzle_integration
    source = inspect.getsource(wbpp_drizzle_integration)
    assert "native_v1" not in source
    assert "read_xdrz" not in source
    assert Path(wbpp_drizzle_integration.__file__).is_file()


# Full-image and weight-map SHA256 values recorded from PI 1.9.5 build1706,
# native_v1 corpus. Hashes cover every output sample, including image borders.
# They are native outputs, not values generated by the implementation under test.
_NATIVE_HASHES = [
    ("41dd5489207374e599b59518f59e5513378599dbd3d39bcf1a90e0c38adbd208", "db43fb53e2b2f60ce4120cb9917f8d9f708e7a945d94df50ce87c5bc61db5d4b"),
    ("0c7586fee5a5acdf576ccdc62caea646490ed8f89c24b03932f61430ed19b052", "96e3980fa9ffe672eb47dc20643f50d17e42e3943f2bc635618f769e0744b875"),
    ("e6373da8f50ad7d5e982634cefc533529cab153622759900e3fee5a450305c2c", "49ab7db2518c8b6eea92767c4ac3447a0b4c34bae2e68da7e3ee72e1d87dfa50"),
    ("f89f485c3ff8d3dba4bac23213a1deddf74808b7c528d9c4e813d752d5526543", "61a17615358c095672016cdea4ffd56397bbe5c6088801e4abd2ff5d3e540d90"),
    ("01c388bf9117c60852346d41ed5cd703fc791d8c78167b5cd288da33c06ba993", "6d8531dbb32573cf923ff5e0c5f534d9d592677213d7131b8ffd7059284de4c2"),
    ("641da1845940f8f63f2ba742956cf2c178f41390269026dbca92b2cd5b59b52b", "7a0864b6d57730718c2ab898efe4ee068fb0f775d90fddc919f3aa781ed591f5"),
    ("0bfda94348e33d3234432f35a7fe859f71ff68ef0ce705909f20b257c91b96b0", "a2fa3ba384554039acc59deb62f3c52c00fd421b0040503a36a69882ca2a5986"),
    ("8b47d15768eec622ad98e2d7438b2248d2c8a3a07e0c4900bce2455907f3f5c2", "5d313387d3fb6070cccdb23946f712c49a89ef6f0135fab13bb4e2f27dde7f29"),
    ("255295ab0842f41a7b24a5a685fb1c31cf0cf101dcaa4d1f69382425bcaa0341", "c95f3a09d345188f4d16259978fa7cb3f5e95cfc91553435b514fe3ea5bcdd40"),
]


@pytest.mark.parametrize("kernel", range(9))
@pytest.mark.parametrize("fast", (False, True))
def test_recorded_native_all_kernel_samples(kernel, fast):
    yy, xx = np.mgrid[:32, :32]
    images = []
    for i in range(3):
        a = (0.1 + 0.006 * xx + 0.003 * yy + 0.01 * i).astype(np.float32)
        a[5 + i, 8 + i] = 0
        images.append(a)
    matrices = identity_matrices()
    matrices[:, :2, 2] = [(0, 0), (0.23, -0.37), (-0.42, 0.19)]
    result = integrate_drizzle_gpu(
        images, matrices, weights=[1, 1.2, 1.4],
        config=DrizzleConfig(kernel=kernel, use_lut=fast),
    )
    digest = hashlib.sha256(result.pixels.tobytes() + result.weights.tobytes()).hexdigest()
    assert digest == _NATIVE_HASHES[kernel][int(fast)]


@pytest.mark.parametrize("scenario,fast,kernel,expected", [
    ("projective", True, 0, "03a342062ed444b863256883cdd65b70fd598f1caa2c3b2e7e7a952cdd3e0d04"),
    ("pedestal", False, 0, "4d4395bc9e2d49f87e4fbf7505e383733c3120f1142075c294743a31c8824039"),
    ("pedestal", True, 4, "06fe6e194303c07523ec24496e9c3962a0d525a8ebfdadf0447cb755c03a8e87"),
])
def test_recorded_native_pedestal_and_projective_rounding(scenario, fast, kernel, expected):
    # native_v2 uses the same seeded stream for successive scenario families.
    rng = np.random.default_rng(526147)
    scenario_index = 1 if scenario == "projective" else 3
    rng.uniform(0.1, 0.6, (scenario_index, 3, 32, 32))
    images = []
    matrices = identity_matrices()
    for i in range(3):
        image = rng.uniform(0.1, 0.6, (32, 32)).astype(np.float32)
        image[0, 0] = 0
        images.append(image)
        matrices[i, 0, 2] = i * 0.123
        matrices[i, 1, 2] = -i * 0.271
        if scenario == "projective":
            theta = (i - 1) * 0.131
            matrices[i, :2, :2] = [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]
            matrices[i, 2, :2] = [0.00031 * i, -0.000217 * i]
    result = integrate_drizzle_gpu(
        images, matrices, weights=[1, 1.2, 1.4],
        pedestals=[0.03, 0.06, 0.09] if scenario == "pedestal" else None,
        config=DrizzleConfig(scale=2, drop_shrink=0.73, kernel=kernel, use_lut=fast),
    )
    assert hashlib.sha256(result.pixels.tobytes() + result.weights.tobytes()).hexdigest() == expected


@pytest.mark.parametrize("kernel", range(9))
@pytest.mark.parametrize("fast", (False, True))
@pytest.mark.parametrize("scale", (1, 3))
def test_resident_accumulator_is_bit_exact_to_legacy(kernel, fast, scale):
    rng = np.random.default_rng(46395)
    images = [rng.uniform(0.001, 0.6, (13, 17)).astype(np.float32) for _ in range(4)]
    for i, image in enumerate(images):
        image[i, i + 1] = 0
    matrices = identity_matrices(4)
    matrices[:, :2, 2] = [(0, 0), (0.23, -0.37), (-0.42, 0.19), (0.07, 0.34)]
    masks = [np.zeros((13, 17), np.uint8) for _ in images]
    masks[2][4:8, 7:10] = 2
    kwargs = dict(weights=[1, 1.2, 0.7, 0.5], pedestals=[0.03, 0.06, 0.09, 0.015],
                  rejection_masks=masks, config=DrizzleConfig(scale=scale, kernel=kernel, use_lut=fast))
    legacy = integrate_drizzle_gpu(images, matrices, resident=False, **kwargs)
    resident = integrate_drizzle_gpu(images, matrices, geometry_rows=5, **kwargs)
    np.testing.assert_array_equal(resident.pixels.view(np.uint32), legacy.pixels.view(np.uint32))
    np.testing.assert_array_equal(resident.weights.view(np.uint32), legacy.weights.view(np.uint32))
    assert resident.audit["memory"]["accumulator_upload_bytes"] == 0
    assert resident.audit["memory"]["downloaded_bytes"] == resident.pixels.nbytes + resident.weights.nbytes


@pytest.mark.parametrize("layout", ("grid", "quads", "fast"))
def test_resident_geometry_rows_preserve_nonlinear_mapping(layout):
    rng = np.random.default_rng(71542)
    images = [rng.uniform(0.1, 0.6, (8, 11)).astype(np.float32) for _ in range(3)]
    scale = 3
    fast = layout == "fast"
    yy, xx = np.mgrid[:24 + (layout == "grid"), :33 + (layout == "grid")].astype(np.float64)

    def distort(x, y):
        return np.stack((x + 0.02 * np.sin(y), y + 0.01 * np.cos(x)), axis=-1)

    if fast:
        mappings = {"source_centers": [distort((xx + 0.5) / scale, (yy + 0.5) / scale)] * 3,
                    "source_edge_centers": [distort((xx + 1) / scale, (yy + 0.5) / scale)] * 3}
    elif layout == "grid":
        mappings = {"source_vertices": [distort(xx / scale, yy / scale)] * 3}
    else:
        quads = np.stack([distort(xx / scale + dx / scale, yy / scale + dy / scale)
                          for dx, dy in [(0, 1), (0, 0), (1, 0), (1, 1)]], axis=2)
        mappings = {"source_vertices": [quads] * 3}
    kwargs = dict(config=DrizzleConfig(scale=scale, use_lut=fast, kernel=1), **mappings)
    legacy = integrate_drizzle_gpu(images, identity_matrices(), resident=False, **kwargs)
    resident = integrate_drizzle_gpu(images, identity_matrices(), geometry_rows=7, **kwargs)
    np.testing.assert_array_equal(resident.pixels.view(np.uint32), legacy.pixels.view(np.uint32))
    np.testing.assert_array_equal(resident.weights.view(np.uint32), legacy.weights.view(np.uint32))
