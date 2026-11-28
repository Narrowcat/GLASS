"""CUDA PSF tests; these test fitted photometry, not just an API round-trip."""

from __future__ import annotations

import math

import numpy as np
import pytest

from glass.engine.wbpp_gpu import CUDAUnavailableError, _load_native
from glass.engine.wbpp_psf import fit_psf_catalog_gpu
from glass.engine.wbpp_psf import fit_psf_crops_gpu
from glass.engine.wbpp_psf import refine_star_alignment_psf_gpu


@pytest.fixture(scope="module")
def cuda_psf():
    try:
        module = _load_native()
        if not module.cuda_available() or not getattr(module, "cuda_psf_fitting", False):
            pytest.skip("independent CUDA PSF module is not built")
    except CUDAUnavailableError:
        pytest.skip("independent CUDA PSF module is not installed")


@pytest.fixture(scope="module")
def cuda_cooperative(cuda_psf):
    if not getattr(_load_native(), "cuda_psf_cooperative", False):
        pytest.skip("cooperative CUDA PSF module is not built")


@pytest.mark.parametrize(
    "model",
    ["gaussian", "moffat25", "moffat4", "moffat6", "moffat8", "moffat10", "moffat15", "lorentzian"],
)
@pytest.mark.parametrize("center_offset,tolerance", [(0.5, 1e-6), (0.0, 1e-8)])
def test_cooperative_fixed_models_preserve_all_fields(
    cuda_cooperative, model, center_offset, tolerance
):
    image, catalog = _native_noisy_psf_fixture()
    # Repeated centroids exercise the same immutable duplicate-rejection pass.
    catalog = np.vstack((catalog, catalog[:1]))
    options = dict(model=model, center_offset=center_offset, tolerance=tolerance)
    serial = fit_psf_catalog_gpu(image, catalog, cooperative=False, **options)
    parallel = fit_psf_catalog_gpu(image, catalog, cooperative=True, **options)
    np.testing.assert_array_equal(
        parallel["catalog"].view(np.uint64), serial["catalog"].view(np.uint64)
    )
    assert parallel["cooperative"] and not serial["cooperative"]


@pytest.mark.parametrize("width,height", [(31, 33), (32, 32), (25, 41), (32, 34)])
@pytest.mark.parametrize("kind", ["noisy", "plateau", "negative", "signed_zero", "nonfinite", "capacity"])
@pytest.mark.parametrize("model", ["moffat4", "auto"])
def test_cooperative_sampling_rank_boundary_and_ieee_failure_parity(
    cuda_cooperative, width, height, kind, model
):
    # 1023/1024/1025 samples straddle the cooperative-rank boundary. Odd/even
    # ranks, duplicate values, IEEE fallback and early failure must retain the
    # complete sampling, solver and photometry result, not just the median.
    yy, xx = np.mgrid[:80, :80]
    cx, cy = 10 + width / 2, 10 + height / 2
    kernel = (1 + ((xx + .5 - cx) / 3.2) ** 2 + ((yy + .5 - cy) / 2.3) ** 2) ** -4
    image = np.asarray(.031 + .42 * kernel, dtype=np.float32)
    if kind == "noisy":
        image += np.random.default_rng(73).normal(0, .0001, image.shape).astype(np.float32)
    elif kind == "plateau":
        image[kernel < .0001] = np.float32(.031)
    elif kind == "negative":
        image -= np.float32(.12)
    elif kind == "signed_zero":
        image[kernel < .0001] = np.float32(-0.0)
    elif kind == "nonfinite":
        image[10, 10] = np.float32(np.nan)
    catalog = np.array([[cx - .5, cy - .5, 10, 10, 10 + width - 1, 10 + height - 1]])
    options = dict(model=model, adaptive=False, background_variation=1,
                   max_samples=16 if kind == "capacity" else 32768)
    serial = fit_psf_catalog_gpu(image, catalog, cooperative=False, **options)
    parallel = fit_psf_catalog_gpu(image, catalog, cooperative=True, **options)
    np.testing.assert_array_equal(
        parallel["catalog"].view(np.uint64), serial["catalog"].view(np.uint64)
    )


@pytest.mark.parametrize("model,circular,expected", [
    ("moffat4", False, True), ("auto", False, True),
    ("moffat", False, False), ("gaussian", True, False),
])
def test_default_cooperative_policy_preserves_unsupported_solver_families(cuda_cooperative, model, circular, expected):
    image, catalog = _star()
    result = fit_psf_catalog_gpu(image, catalog, model=model, circular=circular)
    assert result["cooperative"] is expected


@pytest.mark.parametrize(
    "center_offset,tolerance,centroid_filter,reject_duplicates",
    [(0.5, 1e-6, True, True), (0.0, 1e-8, False, False)],
    ids=["ic-ln", "ss"],
)
def test_cooperative_auto_preserves_ic_and_ss_profiles(
    cuda_cooperative, center_offset, tolerance, centroid_filter, reject_duplicates
):
    image, catalog = _native_noisy_psf_fixture()
    catalog = np.vstack((catalog, catalog[:1]))
    options = dict(
        model="auto", center_offset=center_offset, tolerance=tolerance,
        centroid_filter=centroid_filter, reject_duplicates=reject_duplicates,
    )
    serial = fit_psf_catalog_gpu(image, catalog, cooperative=False, **options)
    parallel = fit_psf_catalog_gpu(image, catalog, cooperative=True, **options)
    # Includes the winning model, every failure field, and LM iteration count.
    np.testing.assert_array_equal(
        parallel["catalog"].view(np.uint64), serial["catalog"].view(np.uint64)
    )
    assert parallel["valid"].any()


@pytest.mark.parametrize(
    "source_model,expected",
    [("moffat25", 1), ("moffat4", 2), ("moffat6", 3), ("moffat10", 5), ("gaussian", 0)],
)
def test_cooperative_auto_can_select_each_candidate(cuda_cooperative, source_model, expected):
    image, catalog = _star(source_model)
    options = dict(model="auto", adaptive=False)
    serial = fit_psf_catalog_gpu(image, catalog, cooperative=False, **options)
    parallel = fit_psf_catalog_gpu(image, catalog, cooperative=True, **options)
    assert parallel["valid"].tolist() == [True]
    assert parallel["model_code"].tolist() == [expected]
    np.testing.assert_array_equal(
        parallel["catalog"].view(np.uint64), serial["catalog"].view(np.uint64)
    )


@pytest.mark.parametrize("max_samples", [16, 32768])
@pytest.mark.parametrize("model", ["moffat4", "auto"])
def test_cooperative_mixed_sampling_failures_are_block_local(cuda_cooperative, max_samples, model):
    star, catalog = _star()
    image = np.full((96, 160), 0.03, dtype=np.float32)
    image[:64, :64] = star
    image[30, 94] = np.nan
    catalog = np.vstack(
        (catalog, [96, 30, 88, 22, 104, 38], [140, 75, 132, 67, 148, 83], [20, 90, 20, 90, 21, 91])
    )
    options = dict(model=model, adaptive=False, reject_duplicates=False, max_samples=max_samples)
    serial = fit_psf_catalog_gpu(image, catalog, cooperative=False, **options)
    parallel = fit_psf_catalog_gpu(image, catalog, cooperative=True, **options)
    np.testing.assert_array_equal(
        parallel["catalog"].view(np.uint64), serial["catalog"].view(np.uint64)
    )
    if model == "auto":
        # All-invalid Auto retains the first candidate, including its failure
        # reason, instead of a later model's status or stale successful state.
        assert not parallel["valid"][1:].any()
        assert parallel["model_code"][1:].tolist() == [1, 1, 1]


@pytest.mark.parametrize("model", ["moffat4", "auto"])
def test_cooperative_noise_fits_preserve_failure_and_iteration_fields(cuda_cooperative, model):
    image = np.random.default_rng(733).uniform(0.02, 0.04, (48, 64)).astype(np.float32)
    catalog = np.array([[18.2, 18.3, 9, 9, 28, 28], [45.3, 29.2, 35, 19, 55, 39]])
    options = dict(model=model, adaptive=False, reject_duplicates=False, tolerance=1e-8)
    serial = fit_psf_catalog_gpu(image, catalog, cooperative=False, **options)
    parallel = fit_psf_catalog_gpu(image, catalog, cooperative=True, **options)
    np.testing.assert_array_equal(
        parallel["catalog"].view(np.uint64), serial["catalog"].view(np.uint64)
    )


@pytest.mark.parametrize(
    "model",
    [
        "gaussian",
        "moffat",
        "moffat25",
        "moffat4",
        "moffat6",
        "moffat8",
        "moffat10",
        "moffat15",
        "lorentzian",
        "auto",
    ],
)
def test_independent_crop_batch_matches_individual_fits(cuda_psf, model):
    rng = np.random.default_rng(80927)
    yy, xx = np.mgrid[:40, :40].astype(np.float64)
    images, catalog = [], []
    for i in range(3):
        cx, cy = 17.3 + i * 2, 18.2 + i
        q = ((xx + 0.5 - cx) / (2.5 + i * 0.2)) ** 2
        q += ((yy + 0.5 - cy) / (1.8 + i * 0.1)) ** 2
        images.append(0.03 + (0.3 + i * 0.1) * (1 + q) ** -4 + rng.normal(0, 0.0001, (40, 40)))
        catalog.append([cx, cy, -3 + i, -2, 43 - i, 41])
    images = np.asarray(images, dtype=np.float32)
    catalog = np.asarray(catalog, dtype=np.float64)
    batch = fit_psf_crops_gpu(images, catalog, model=model)
    separate = []
    for i in range(3):
        row = fit_psf_catalog_gpu(
            images[i],
            catalog[i : i + 1],
            model=model,
            adaptive=False,
            center_offset=0,
            tolerance=1e-8,
            centroid_filter=False,
            reject_duplicates=False,
            max_samples=1600,
        )["catalog"][0].copy()
        row[26] = i
        separate.append(row)
    np.testing.assert_array_equal(
        batch["catalog"].view(np.uint64), np.array(separate).view(np.uint64)
    )
    assert batch["max_samples"] == 1600
    assert batch["independent_crops"] and not batch["duplicates_rejected"]


def test_empty_crop_batch(cuda_psf):
    result = fit_psf_crops_gpu(np.empty((0, 40, 40)), np.empty((0, 6)))
    assert result["catalog"].shape == (0, 29)


def test_crop_batch_shape_validation():
    with pytest.raises(ValueError, match="one row per crop"):
        fit_psf_crops_gpu(np.zeros((2, 40, 40)), np.zeros((1, 6)))
    with pytest.raises(ValueError, match="positive H,W"):
        fit_psf_crops_gpu(np.zeros((2, 0, 40)), np.zeros((2, 6)))


def _star(model="moffat4", *, center=(30.3, 29.8), axes=(3.2, 2.3), theta=0.4):
    yy, xx = np.mgrid[:64, :64]
    dx, dy = xx + 0.5 - center[0], yy + 0.5 - center[1]
    u, v = dx * np.cos(theta) - dy * np.sin(theta), dx * np.sin(theta) + dy * np.cos(theta)
    q = (u / axes[0]) ** 2 + (v / axes[1]) ** 2
    if model == "gaussian":
        kernel = np.exp(-0.5 * q)
    else:
        beta = {
            "moffat25": 2.5,
            "moffat4": 4,
            "moffat6": 6,
            "moffat8": 8,
            "moffat10": 10,
            "moffat15": 1.5,
            "lorentzian": 1,
        }[model]
        kernel = (1 + q) ** (-beta)
    pixels = np.asarray(0.031 + 0.42 * kernel, dtype=np.float32)
    return pixels, np.array([[center[0] - 0.5, center[1] - 0.5, 18, 17, 43, 42]])


@pytest.mark.parametrize(
    "model",
    ["moffat25", "moffat4", "moffat6", "moffat8", "moffat10", "moffat15", "gaussian", "lorentzian"],
)
def test_elliptical_psf_parameters_and_source_photometry(cuda_psf, model):
    image, catalog = _star(model)
    result = fit_psf_catalog_gpu(
        image, catalog, model=model, adaptive=False, background_variation=1
    )
    assert result["valid"].tolist() == [True]
    np.testing.assert_allclose(
        [result[k][0] for k in ("B", "A", "cx", "cy", "sx", "sy", "theta")],
        [0.031, 0.42, 30.3, 29.8, 3.2, 2.3, math.degrees(0.4)],
        atol=5e-6,
        rtol=0,
    )
    x0, y0, x1, y1 = result["rect"][0]
    assert (x0, y0, x1, y1) == (18, 17, 44, 43)
    residual = image[y0:y1, x0:x1].astype(np.float64) - result["B"][0]
    np.testing.assert_allclose(result["flux"][0], np.maximum(residual, 0).sum(), atol=1e-12)
    radius = {
        "moffat25": 1.229588,
        "moffat4": 0.882201,
        "moffat6": 0.683959,
        "moffat8": 0.577513,
        "moffat10": 0.508847,
        "moffat15": 1.908295,
        "gaussian": 2.145966,
        "lorentzian": 9,
    }[model]
    yy, xx = np.mgrid[y0:y1, x0:x1]
    aperture = ((xx + 0.5 - result["cx"][0]) / (radius * result["sx"][0] + 1)) ** 2 + (
        (yy + 0.5 - result["cy"][0]) / (radius * result["sy"][0] + 1)
    ) ** 2 <= 1
    accepted = aperture & (residual > 0)
    assert result["signal_count"][0] == np.count_nonzero(accepted)
    np.testing.assert_allclose(result["signal"][0], residual[accepted].sum(), atol=1e-12)


def test_adaptive_sampling_and_explicit_capacity_failure(cuda_psf):
    image, catalog = _star()
    catalog[:, 2:] = (28, 27, 33, 32)
    result = fit_psf_catalog_gpu(image, catalog)
    assert result["valid"].tolist() == [True]
    assert result["rect"][0, 2] - result["rect"][0, 0] > 10
    failed = fit_psf_catalog_gpu(image, catalog, max_samples=16)
    assert failed["status"].tolist() == [2]


def test_background_is_constrained_without_refitting_amplitude(cuda_psf):
    image, catalog = _star("lorentzian")
    result = fit_psf_catalog_gpu(image, catalog, model="lorentzian", adaptive=False)
    assert result["valid"].all()
    assert result["B"][0] == result["initial_background"][0]
    assert result["B"][0] > 0.05
    assert result["A"][0] == pytest.approx(0.42, abs=1e-7)


def test_native_float_parameter_minimums(cuda_psf):
    image, catalog = _star()
    result = fit_psf_catalog_gpu(image, catalog, background_variation=0.005, centroid_tolerance=0)
    assert result["status"].tolist() == [8]


@pytest.mark.parametrize(
    "source_model,expected",
    [("moffat25", 1), ("moffat4", 2), ("moffat6", 3), ("moffat10", 5), ("gaussian", 0)],
)
def test_auto_selects_best_valid_model_on_gpu(cuda_psf, source_model, expected):
    image, catalog = _star(source_model)
    result = fit_psf_catalog_gpu(image, catalog, model="auto", adaptive=False)
    assert result["valid"].tolist() == [True]
    assert result["model_code"].tolist() == [expected]
    assert result["mad"][0] < 1e-8


def test_duplicate_centroids_remove_both_sources(cuda_psf):
    image, catalog = _star()
    catalog = np.repeat(catalog, 2, axis=0)
    result = fit_psf_catalog_gpu(image, catalog, adaptive=False)
    assert result["status"].tolist() == [9, 9]
    kept = fit_psf_catalog_gpu(image, catalog, adaptive=False, reject_duplicates=False)
    assert kept["valid"].all()
    assert kept["source_index"].tolist() == [0, 1]


def test_nonfinite_sample_and_flat_field_fail_explicitly(cuda_psf):
    image, catalog = _star()
    image[30, 30] = np.nan
    result = fit_psf_catalog_gpu(image, catalog, adaptive=False)
    assert result["status"].tolist() == [3]
    result = fit_psf_catalog_gpu(np.full((64, 64), 0.031, dtype=np.float32), catalog)
    assert not result["valid"].any()


def test_empty_catalog_and_extra_detector_columns(cuda_psf):
    image, catalog = _star()
    empty = fit_psf_catalog_gpu(image, np.empty((0, 24)))
    assert empty["catalog"].shape == (0, 29)
    full = np.zeros((1, 24))
    full[:, :6] = catalog
    result = fit_psf_catalog_gpu(image, full, adaptive=False)
    assert result["valid"].all()


@pytest.mark.parametrize(
    "options",
    [
        {"model": "undefined"},
        {"growth": 0},
        {"growth": float("nan")},
        {"tolerance": 0},
        {"max_samples": True},
        {"max_samples": 0},
        {"adaptive": 1},
        {"reject_duplicates": "yes"},
        {"cooperative": 1},
        {"cooperative": True, "model": "moffat"},
        {"cooperative": True, "model": "gaussian", "circular": True},
    ],
)
def test_invalid_controls_rejected_before_cuda(options):
    image, catalog = _star()
    with pytest.raises(ValueError):
        fit_psf_catalog_gpu(image, catalog, **options)


def test_missing_psf_extension_never_falls_back(monkeypatch):
    from glass.engine import wbpp_psf

    monkeypatch.setattr(wbpp_psf, "_backend", lambda: object())
    image, catalog = _star()
    with pytest.raises(CUDAUnavailableError, match="PSF"):
        fit_psf_catalog_gpu(image, catalog)


def _native_noisy_psf_fixture():
    sources = [
        (36.3, 35.8, 0.25, 2.8, 2.3, 0.1),
        (88.7, 43.2, 0.38, 3.1, 2.2, 0.5),
        (143.2, 31.7, 0.16, 2.5, 2.0, 1.0),
        (211.5, 48.8, 0.29, 3.0, 2.6, -0.4),
        (48.7, 117.3, 0.33, 3.5, 2.7, 0.8),
        (111.6, 134.8, 0.2, 2.9, 2.2, -0.7),
        (181.2, 119.4, 0.4, 3.6, 2.9, 0.2),
        (219.3, 164.2, 0.23, 3.0, 2.5, 0.4),
    ]
    yy, xx = np.mgrid[:192, :256].astype(float)
    xx += 0.5
    yy += 0.5
    image = 0.025 + 0.000004 * xx + 0.000003 * yy
    image += np.random.default_rng(8675309).normal(0, 0.0005, (192, 256))
    catalog = []
    for cx, cy, amplitude, sx, sy, theta in sources:
        u = (xx - cx) * np.cos(theta) + (yy - cy) * np.sin(theta)
        v = -(xx - cx) * np.sin(theta) + (yy - cy) * np.cos(theta)
        image += amplitude * (1 + (u / sx) ** 2 + (v / sy) ** 2) ** -4
        catalog.append(
            [
                cx - 0.5,
                cy - 0.5,
                math.floor(cx) - 8,
                math.floor(cy) - 8,
                math.floor(cx) + 8,
                math.floor(cy) + 8,
            ]
        )
    return np.clip(image, 0, 1).astype(np.float32), np.asarray(catalog)


def test_actual_pixinsight_1706_noisy_psf_oracle(cuda_psf):
    image, catalog = _native_noisy_psf_fixture()
    # Native values captured with the installed PSF.fitSource, tolerance=1e-6.
    # Evidence: native_probes/independent_psf_centers_v1/native_report.json.
    # Unlike an ideal-model fit, this checks noisy finite-region background,
    # adaptive sampling, ellipticity, and source-pixel aperture photometry.
    expected = np.array(
        [
            [
                0.025260859055049937,
                0.24991978003808485,
                2.7998132556294744,
                2.302643348343745,
                175.00894666655654,
                0.0003940118123404326,
                1.9164933040396241,
                1.601481247844553,
                34,
            ],
            [
                0.02548883421454589,
                0.379524642000093,
                3.10603864365744,
                2.202580782398161,
                151.3438918030919,
                0.0003762948817088278,
                2.935004325637612,
                2.554856599363865,
                35,
            ],
            [
                0.025709983693120025,
                0.15915218947339374,
                2.514598206289246,
                2.0056769412964517,
                122.5096711946438,
                0.0003793430428922749,
                1.072269103987108,
                0.792871442425208,
                27,
            ],
            [
                0.025988836022161857,
                0.2900787288424865,
                2.999578757008551,
                2.5992954407477287,
                22.734132056509758,
                0.00036961429198103065,
                2.5792565862164705,
                2.2254977232080186,
                38,
            ],
            [
                0.02554665069944369,
                0.33030800553147593,
                3.496635437766097,
                2.6981426142529945,
                134.1063104959658,
                0.00037457524175301966,
                3.4744758704087304,
                3.0416429235040994,
                45,
            ],
            [
                0.025852627827873086,
                0.19981542460352625,
                2.900770976714337,
                2.201349816754892,
                40.24113062270088,
                0.0003749819530519489,
                1.557900487151547,
                1.2621721908745585,
                35,
            ],
            [
                0.02606950902964047,
                0.39988352231540564,
                3.598610474587097,
                2.9028707755838896,
                168.54654899935812,
                0.00038717665003163007,
                4.581165295555596,
                4.071413015681583,
                47,
            ],
            [
                0.026375220707396185,
                0.22971311648493864,
                3.003508554124221,
                2.501117093935462,
                156.89434990196287,
                0.00039178529218699174,
                2.0334466200967056,
                1.6948264825461088,
                36,
            ],
        ]
    )
    result = fit_psf_catalog_gpu(image, catalog)
    assert result["valid"].all()
    actual = np.column_stack(
        [
            result[k]
            for k in ("B", "A", "sx", "sy", "theta", "mad", "flux", "signal", "signal_count")
        ]
    )
    np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))


def test_actual_pixinsight_1706_wide_sampling_oracle(cuda_psf):
    # Native evidence: independent_psf_width20_v1/native_report.json.
    # Initial equal axes 6.3 produce a tiny nonzero native rotation derivative.
    # This fixture protects the large-angle LM behavior missed by ideal fits.
    image, catalog = _native_noisy_psf_fixture()
    catalog[:, 2:4] -= 2
    catalog[:, 4:6] += 2
    expected = np.array(
        [
            [
                0.025551455621930678,
                0.1868126922778485,
                2.566825626169482,
                1.9939970039781172,
                164.99040869232377,
                0.0004802935414920636,
                1.8217275540406812,
                1.5631532684014542,
                29,
            ],
            [
                0.025902334170180813,
                0.29076111570235885,
                2.4255678235909466,
                2.3153805208163303,
                57.91051636103932,
                0.0005253010057441191,
                2.7638768152602764,
                2.497453031938129,
                30,
            ],
            [
                0.02592380975769902,
                0.10268188325473442,
                2.317482809915763,
                1.6852963459851282,
                95.10881016977855,
                0.0004321395108376187,
                1.0266456782041111,
                0.7737510459662805,
                24,
            ],
            [
                0.026295174435553213,
                0.23710456236558192,
                2.5887579821849753,
                2.508417888913252,
                66.48794090816105,
                0.0004649152814253668,
                2.472860136172565,
                2.1767889535917333,
                33,
            ],
            [
                0.02579896172240507,
                0.2882668653316809,
                3.387259632282438,
                2.366024483664008,
                134.8730322707802,
                0.0004699927374476564,
                3.390658222226753,
                2.9548866465056896,
                39,
            ],
            [
                0.02608671163351068,
                0.14659154422029314,
                2.343269518935072,
                2.2390695210983864,
                57.47102306150362,
                0.00043352488886865296,
                1.4838268376506762,
                1.2321280887217216,
                29,
            ],
            [
                0.026324840576613252,
                0.3632851223422058,
                3.4645895614559747,
                2.6771350066319766,
                167.64080497724507,
                0.00046237684780949326,
                4.484962504737574,
                4.023820934036142,
                44,
            ],
            [
                0.02661581449381699,
                0.18500431101628453,
                2.718784015746672,
                2.2535591826841297,
                19.14422797085127,
                0.0004555493421081074,
                1.9649884875493768,
                1.6513964920688673,
                32,
            ],
        ]
    )
    result = fit_psf_catalog_gpu(image, catalog)
    assert result["valid"].all()
    actual = np.column_stack(
        [
            result[k]
            for k in ("B", "A", "sx", "sy", "theta", "mad", "flux", "signal", "signal_count")
        ]
    )
    np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))


def test_native_merged_sincos_bit_patterns_on_cuda(cuda_psf):
    # Actual MSVC merged routine oracle, including real pathological fit angles.
    # Its cosine lane rounds abs(x)+pi/2 before sine reduction; std::cos differs.
    rows = [
        ("0x0.0p+0", "0x0.0p+0", "0x1.0000000000000p+0"),
        ("-0x0.0p+0", "-0x0.0p+0", "0x1.0000000000000p+0"),
        ("-0x1.93fce4a6d176ap+45", "0x1.24007413c3cc4p-1", "0x1.a46db11217c4bp-1"),
        ("-0x1.3052cfaa68b5ep+47", "0x1.d2de051507001p-1", "0x1.9c9d683e19ea2p-2"),
        ("0x1.2c2797489c30cp+44", "-0x1.63854fa61ea10p-1", "-0x1.709cffba4de11p-1"),
        ("0x1.68e8b7c1dfc84p+45", "0x1.ed402dd21df6bp-2", "-0x1.c091496ba051ep-1"),
        ("0x1.fffffffffffffp+1023", "0x1.452fc98b34e97p-8", "0x1.452fc98b34e97p-8"),
        ("-0x1.fffffffffffffp+1023", "-0x1.452fc98b34e97p-8", "0x1.452fc98b34e97p-8"),
        ("0x1.0000000000000p+0", "0x1.aed548f090ceep-1", "0x1.14a280fb5068bp-1"),
        ("0x1.0000000000000p-27", "0x1.0000000000000p-27", "0x1.fffffffffffffp-1"),
        ("0x1.0000000000000p+24", "-0x1.8f22f8433d6efp-1", "0x1.40ad67ed4c101p-1"),
        ("-0x1.0000000000000p+24", "0x1.8f22f8433d6efp-1", "0x1.40ad67ed4c101p-1"),
    ]
    values = np.array([[float.fromhex(v) for v in row] for row in rows])
    actual = _load_native()._psf_sincos(values[:, 0])
    np.testing.assert_array_equal(actual.view(np.uint64), values[:, 1:].copy().view(np.uint64))


def test_native_atan2_bit_patterns_on_cuda(cuda_psf):
    # Native UCRT oracle for actual fitted-angle sin/cos values. These include
    # last-bit differences from CUDA's built-in atan2 and both negative sectors.
    rows = np.array(
        [
            (0x3FE24007413C3CC4, 0x3FEA46DB11217C4B, 0x3FE36CEFBDFD9638),
            (0x3FED2DE051507001, 0x3FD9C9D683E19EA2, 0x3FF279A7A9632B6B),
            (0xBFE63854FA61EA10, 0xBFE709CFFBA4DE11, 0xC002FE82BA1304F1),
            (0x3FDED402DD21DF6B, 0xBFEC091496BA051E, 0x40051C768E3DB73D),
            (0x3F7452FC98B34E97, 0x3F7452FC98B34E97, 0x3FE921FB54442D18),
            (0x3FEAED548F090CEE, 0x3FE14A280FB5068B, 0x3FF0000000000000),
            (0x3FD8D11D238C3201, 0x3FD8D11D238C3201, 0x3FE921FB54442D18),
            (0xBFE8596F7F6E54CB, 0x3FE8596F7F6E54CB, 0xBFE921FB54442D18),
        ],
        dtype=np.uint64,
    )
    actual = _load_native()._psf_atan2(rows[:, :2].copy().view(np.float64))
    np.testing.assert_array_equal(actual.view(np.uint64), rows[:, 2])


def test_circular_gaussian_has_one_fitted_width(cuda_psf):
    image, catalog = _star("gaussian", axes=(2.7, 2.7))
    result = fit_psf_catalog_gpu(
        image, catalog, model="gaussian", circular=True, adaptive=False, tolerance=1e-8
    )
    assert result["valid"].tolist() == [True]
    assert result["sx"][0] == result["sy"][0]
    assert result["theta"][0] == 0
    np.testing.assert_allclose(
        [result[k][0] for k in ("B", "A", "cx", "cy", "sx")],
        [0.031, 0.42, 30.3, 29.8, 2.7],
        atol=2e-7,
        rtol=0,
    )
    with pytest.raises(ValueError, match="Gaussian"):
        fit_psf_catalog_gpu(image, catalog, model="moffat4", circular=True)


def test_sa_psf_reconsiders_detector_size_and_duplicate_flags(cuda_psf):
    from glass.engine.wbpp_star_detector import detect_stars_gpu

    image, _ = _native_noisy_psf_fixture()
    detected = detect_stars_gpu(image)
    baseline = refine_star_alignment_psf_gpu(image, detected)
    assert len(baseline["stars"]) > 3
    for previous_status in (13, 14):
        altered = dict(detected)
        altered["status"] = detected["status"].copy()
        altered["status"][altered["status"] == 0] = previous_status
        actual = refine_star_alignment_psf_gpu(image, altered)
        np.testing.assert_array_equal(
            actual["stars"].view(np.uint64), baseline["stars"].view(np.uint64)
        )
    rejected = refine_star_alignment_psf_gpu(image, detected, centroid_tolerance=0)
    assert len(rejected["stars"]) == 0
    assert not rejected["valid"].any()
    assert np.count_nonzero(rejected["status"] == 28) > 0
    duplicate = dict(detected)
    source_index = int(baseline["source_index"][0])
    duplicate["catalog"] = np.vstack((detected["catalog"], detected["catalog"][source_index]))
    duplicate["status"] = np.append(detected["status"], np.int32(0))
    result = refine_star_alignment_psf_gpu(image, duplicate)
    assert result["status"][source_index] == result["status"][-1] == 14
    assert not result["valid"][source_index] and not result["valid"][-1]


@pytest.mark.parametrize("kind", ["normal", "negative", "signed_zero", "nonfinite", "capacity"])
def test_circular_device_preparation_preserves_clipping_and_failure_rows(cuda_psf, kind):
    import gc

    native = _load_native()
    if not getattr(native, "cuda_sa_psf_circular_cooperative", False):
        pytest.skip("circular cooperative device solver is unavailable")
    yy, xx = np.mgrid[:192, :256]
    image = np.full((192, 256), .031, dtype=np.float64)
    for cx, cy, sigma in ((64.4, 70.3, 9), (148.2, 70.4, 6), (238.1, 170.2, 7)):
        image += .4 * np.exp(-.5 * (((xx + .5 - cx) / sigma) ** 2 + ((yy + .5 - cy) / sigma) ** 2))
    image = image.astype(np.float32)
    if kind == "negative":
        image -= np.float32(.12)
    elif kind == "signed_zero":
        image[image < np.float32(.0311)] = np.float32(-0.0)
    elif kind == "nonfinite":
        image[70, 64] = np.float32(np.nan)
    catalog = np.zeros((4, 24), dtype=np.float64)
    catalog[:, :6] = [[63.9, 69.8, 48, 54, 80, 86], [147.7, 69.9, 132, 54, 164, 86],
                     [237.6, 169.7, 222, 154, 254, 186], [290, 70, 274, 54, 306, 86]]
    detected = {"catalog": catalog, "status": np.array([0, 13, 14, 0], dtype=np.int32),
                "audit": {"options": {}}}
    context = native.create_job_transfer_context(pinned_slot_bytes=4096)
    device = None
    try:
        device = context.upload(image)
        options = dict(max_samples=16 if kind == "capacity" else 32768,
                       workspace_bytes=2 * 1024**2, parallel_finalize=True)
        serial = refine_star_alignment_psf_gpu(device, detected, cooperative_circular=False, **options)
        parallel = refine_star_alignment_psf_gpu(device, detected, cooperative_circular=True, **options)
        for key in ("catalog", "psf", "sampling_regions", "valid", "status", "sorted_indices", "stars"):
            np.testing.assert_array_equal(parallel[key].view(np.uint8), serial[key].view(np.uint8))
        assert parallel["min_star_size"] == serial["min_star_size"]
        assert parallel["successful_fits"] == serial["successful_fits"]
    finally:
        device = None
        gc.collect()
        context.close()
    assert all(context.info()[key] == 0 for key in
               ("live_tensors", "live_device_bytes", "live_events", "leaked_device_bytes", "pinned_bytes"))


def test_sa_psf_requires_complete_detector_result():
    image, catalog = _star()
    with pytest.raises(TypeError, match="complete detector"):
        refine_star_alignment_psf_gpu(image, catalog)
    with pytest.raises(ValueError, match="unrefined detector"):
        refine_star_alignment_psf_gpu(image, {"stars": catalog})


def test_actual_pixinsight_1706_sa_psf_catalog_oracle(cuda_psf):
    # Native StarDetector fitPSF=true, circular Gaussian, centroid tolerance .5.
    # Evidence: expansion_v2/psf_registration/native_synthetic_v1.
    from glass.engine.wbpp_star_detector import detect_stars_gpu

    image, _ = _native_noisy_psf_fixture()
    expected = np.array(
        [
            [
                180.6994186227281,
                118.90057809568562,
                175,
                114,
                187,
                125,
                168,
                106,
                194,
                132,
                24.479516983032227,
                4.2875752449035645,
                0.026646554470062256,
                3.982586622238159,
                0.0007730986108072102,
            ],
            [
                48.20124429909527,
                116.80145240270117,
                43,
                112,
                54,
                123,
                36,
                105,
                60,
                129,
                22.092220306396484,
                3.1994400024414062,
                0.026063527911901474,
                2.9845805168151855,
                0.0007081417716108263,
            ],
            [
                88.20090543160842,
                42.70351145478171,
                83,
                38,
                94,
                48,
                76,
                31,
                100,
                55,
                16.085779190063477,
                2.6944570541381836,
                0.025934722274541855,
                2.5156137943267822,
                0.0006218152702786028,
            ],
            [
                211.00133080515212,
                48.299121953185626,
                206,
                44,
                217,
                54,
                199,
                36,
                223,
                60,
                18.29073143005371,
                2.355513095855713,
                0.026354817673563957,
                2.200597047805786,
                0.0005855769850313663,
            ],
            [
                218.80029322669523,
                163.6971096314893,
                214,
                159,
                225,
                169,
                207,
                152,
                231,
                176,
                17.63160514831543,
                1.8286609649658203,
                0.026647087186574936,
                1.682124137878418,
                0.000551956647541374,
            ],
            [
                35.80227397907358,
                35.29633955715315,
                31,
                31,
                42,
                41,
                24,
                23,
                48,
                47,
                15.19464111328125,
                1.7159078121185303,
                0.025543661788105965,
                1.5712581872940063,
                0.0005182852619327605,
            ],
            [
                111.10290630309979,
                134.29719492652137,
                106,
                130,
                117,
                140,
                99,
                122,
                123,
                146,
                14.97606372833252,
                1.3748372793197632,
                0.026062117889523506,
                1.2514598369598389,
                0.00048083270667120814,
            ],
        ],
        dtype=np.float64,
    )
    refined = refine_star_alignment_psf_gpu(image, detect_stars_gpu(image))
    fields = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 22, 23]
    actual = np.ascontiguousarray(refined["stars"][:, fields])
    np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))


def test_actual_pixinsight_1706_variable_moffat_oracle(cuda_psf):
    # Native variable-beta Moffat, tolerance 1e-8; noisy eight-source fixture.
    # Evidence: expansion_v2/psf_variable/native_v1.
    image, catalog = _native_noisy_psf_fixture()
    expected = np.array(
        [
            [
                0.025257209077490992,
                0.25033820413291874,
                36.301604859832445,
                35.80110935644422,
                2.7610532292860825,
                2.2703792258883957,
                175.01392339807882,
                3.9141607019730182,
                0.0003942284854312639,
                1.918856827667521,
                1.6016053470815592,
                34,
                2.430573872269977,
                1.9986302212709344,
                4.941810266888505,
                4.063588216706245,
            ],
            [
                0.025487108530057347,
                0.3797081339495136,
                88.70031963560463,
                43.200380027042264,
                3.093242027551792,
                2.193462337919621,
                151.34613465567662,
                3.9743941202614703,
                0.00037640160218521267,
                2.9361693882870945,
                2.554916998320965,
                35,
                2.700423542710244,
                1.9149091097971709,
                5.480843621897507,
                3.8865449122887483,
            ],
            [
                0.025708778230790305,
                0.15934095278085778,
                143.1955873322,
                31.692132676002174,
                2.4907494728572024,
                1.986394346459498,
                122.48642090258649,
                3.941288549920505,
                0.0003791000444237283,
                1.0730376983460959,
                0.7929039899081106,
                27,
                2.184379407002023,
                1.7420615569232447,
                4.437713024607872,
                3.5391146959388045,
            ],
            [
                0.02598975287657969,
                0.2899999866829677,
                211.50132842223175,
                48.80030108519191,
                3.006959328372075,
                2.6057313182595014,
                22.736994503097712,
                4.015440869055612,
                0.00036959728704476046,
                2.5786307030884195,
                2.225462882740141,
                38,
                2.6104490845137067,
                2.2621286793133266,
                5.292068711614402,
                4.585931392593996,
            ],
            [
                0.025550116892552977,
                0.3300657637356491,
                48.70188576372705,
                117.3016322748954,
                3.520228821124299,
                2.7163628070283594,
                134.10633839223533,
                4.042371870691569,
                0.0003740290592466134,
                3.472070955553324,
                3.0414869448141792,
                45,
                3.0449391062380537,
                2.3496084368769985,
                6.168267779856428,
                4.759705698802289,
            ],
            [
                0.025851457065076744,
                0.1999377280000374,
                111.60325373320487,
                134.80023973547316,
                2.8847557227459903,
                2.1891249167457736,
                40.23303142385228,
                3.965500230720831,
                0.0003752177625300116,
                1.5586817634370078,
                1.2622131675724297,
                35,
                2.5214897510843173,
                1.913457003618817,
                5.118982790773128,
                3.8845898414605537,
            ],
            [
                0.026066506940056213,
                0.4000670713105023,
                181.19918062878818,
                119.40039692774565,
                3.58336500717803,
                2.890619749646964,
                168.54512230674123,
                3.9735438418710842,
                0.0003869366409963763,
                4.5833073504323725,
                4.071554113892038,
                47,
                3.1286693135828454,
                2.5238269866008283,
                6.350176131459451,
                5.122543894513584,
            ],
            [
                0.026379709195532675,
                0.2292953138195502,
                219.29979864942916,
                164.1953483435317,
                3.0527702895421305,
                2.5422868945953545,
                156.87964077993368,
                4.103211147131894,
                0.0003915706159304098,
                2.0304993123377137,
                1.6946648969731948,
                36,
                2.619233248018227,
                2.1812457960352756,
                5.297118750151166,
                4.411336032638228,
            ],
        ],
        dtype=np.float64,
    )
    result = fit_psf_catalog_gpu(
        image,
        catalog,
        model="moffat",
        tolerance=1e-8,
        centroid_filter=False,
        reject_duplicates=False,
    )
    assert result["valid"].all()
    assert (result["model_code"] == 8).all()
    fields = list(range(2, 14)) + list(range(22, 26))
    actual = np.ascontiguousarray(result["catalog"][:, fields])
    np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))


@pytest.mark.parametrize("width,height", [(16, 16), (17, 19), (22, 27)])
@pytest.mark.parametrize("model", ["gaussian", "moffat4"])
def test_fixed_cooperative_pixel_window_boundaries_preserve_scalar_fits(
    cuda_cooperative, width, height, model
):
    yy, xx = np.mgrid[:80, :80]
    cx, cy = 10 + width/2, 10 + height/2
    radius = ((xx+.5-cx)/3.2)**2 + ((yy+.5-cy)/2.3)**2
    kernel = np.exp(-.5*radius) if model == "gaussian" else (1+radius)**-4
    image = np.asarray(.031 + .42*kernel, np.float32)
    image += np.random.default_rng(975).normal(0, .0001, image.shape).astype(np.float32)
    catalog = np.array([[cx-.5, cy-.5, 10, 10, 10+width-1, 10+height-1]])
    options = dict(model=model, adaptive=False, background_variation=1,
        reject_duplicates=False, center_offset=0., centroid_filter=False, tolerance=1e-8)
    serial = fit_psf_catalog_gpu(image, catalog, cooperative=False, **options)
    parallel = fit_psf_catalog_gpu(image, catalog, cooperative=True, **options)
    assert serial["valid"][0]
    assert parallel["catalog"].tobytes() == serial["catalog"].tobytes()
    assert parallel["valid"].tobytes() == serial["valid"].tobytes()
