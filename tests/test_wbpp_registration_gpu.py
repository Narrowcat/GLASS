from __future__ import annotations

import json
import hashlib
import numpy as np
import pytest

from glass.engine import wbpp_registration_gpu as registration
from glass.engine.wbpp_gpu import CUDAUnavailableError, _load_native


@pytest.fixture
def cuda():
    try:
        module = _load_native()
        ready = module.cuda_available() and getattr(module, "cuda_registration", False)
    except (CUDAUnavailableError, RuntimeError):
        ready = False
    if not ready:
        pytest.skip("independent CUDA registration module is unavailable")


def project(matrix, xy):
    q = np.c_[xy, np.ones(len(xy))] @ matrix.T
    return q[:, :2] / q[:, 2:]


def test_uint16_input_decoding_matches_native_raw_reference_pixels(monkeypatch):
    # Observed inside native LIGHT_H_0019_r.xisf after self-registration, where
    # all 4,064,256 interior pixels equal PCL's Float32 reciprocal conversion.
    # These low codes expose the old Float64-division conversion immediately.
    def forbidden():
        raise AssertionError("sample decoding must not initialize CUDA")
    monkeypatch.setattr(registration, "_backend", forbidden)
    source = np.array([[269, 277, 293, 309, 281, 257, 317, 273, 261]], dtype=">u2")
    expected = np.array([[0.004104676656424999, 0.0042267488315701485,
        0.004470893181860447, 0.004715037532150745, 0.004287784919142723,
        0.003921568393707275, 0.004837109707295895, 0.004165712743997574,
        0.00398260448127985]], dtype=np.float32)
    result = registration.decode_star_alignment_uint16(source)
    np.testing.assert_array_equal(result.view(np.uint32), expected.view(np.uint32))
    assert result.flags.c_contiguous
    assert source.dtype == np.dtype(">u2")


def test_uint16_input_decoding_all_codes_and_noncontiguous_storage():
    codes = np.arange(65536, dtype=np.uint16).reshape(256, 256).T
    decoded = registration.decode_star_alignment_uint16(codes)
    old_conversion = (codes.astype(np.float64) / 65535.0).astype(np.float32)
    assert np.count_nonzero(decoded.view(np.uint32) != old_conversion.view(np.uint32)) == 512
    np.testing.assert_array_equal(np.rint(decoded.astype(np.float64) * 65535).astype(np.uint16), codes)
    assert decoded.flags.c_contiguous
    assert decoded.min() == 0 and decoded.max() == 1


@pytest.mark.parametrize("image", [np.zeros((2, 3), dtype=np.float32),
    np.zeros((2, 3), dtype=np.int16), np.zeros((2, 3), dtype=np.uint8),
    np.zeros((2, 3), dtype=np.uint32), np.zeros(3, dtype=np.uint16),
    np.zeros((0, 3), dtype=np.uint16)])
def test_uint16_input_decoding_rejects_inferred_or_malformed_samples(image):
    with pytest.raises(ValueError):
        registration.decode_star_alignment_uint16(image)


@pytest.mark.parametrize("kwargs", [
    {"max_stars": -1}, {"max_stars": True}, {"max_stars": 262145},
    {"polygon_sides": 3}, {"descriptors_per_star": 0}, {"descriptors_per_star": True},
    {"descriptors_per_star": 201}, {"ransac_tolerance": float("nan")},
    {"ransac_tolerance": 0}, {"ransac_max_iterations": 10001},
    {"descriptor_tolerance": 1}, {"seed": 0}, {"seed": 2**64},
    {"use_scale_differences": 1}, {"scale_tolerance": 0},
    {"rigid_transformations": 1}, {"use_triangles": 1},
])
def test_explicit_parameter_limits(kwargs):
    with pytest.raises(ValueError):
        registration.RegistrationSettings(**kwargs).validate()


@pytest.mark.parametrize("xy", [np.zeros((10, 3)), np.zeros(10),
                                     np.full((8, 2), np.nan), np.full((8, 2), 1e8)])
def test_invalid_catalog_before_cuda(xy):
    with pytest.raises(ValueError):
        registration.match_catalogs(xy, np.zeros((8, 2)))


def test_no_implicit_cpu_fallback(monkeypatch):
    def unavailable():
        raise CUDAUnavailableError("unavailable")
    monkeypatch.setattr(registration, "_backend", unavailable)
    with pytest.raises(CUDAUnavailableError):
        registration.match_catalogs(np.zeros((8, 2)), np.zeros((8, 2)))


def test_failed_model_audit_is_strict_json():
    raw = {"summary": {"pairs": 9, "success": False, "failure_code": 2, "log_nfa": float("inf")}}
    with pytest.raises(registration.RegistrationError) as exc:
        registration._finish(raw, registration.RegistrationSettings(), paired=True)
    assert exc.value.audit["summary"]["log_nfa"] is None
    json.dumps(exc.value.audit, allow_nan=False)


def test_native_binary_descriptor_fixture(cuda):
    # Direct invocation of ImageRegistration-pxm.dll RVA 0x37a70, 2026-10-09.
    # The ABI harness is development evidence only, not imported by production.
    xy = np.array([[5., 8.], [90., 23.], [40., 30.], [22., 44.], [52., 60.]])
    expected = np.array([-0.11006711423397064, 0.6429530382156372,
                         0.14228187501430511, 1.1395972967147827,
                         0.2630872428417206, 0.6241610646247864], dtype=np.float32)
    expected = np.tile(expected, (5, 1))
    # The native function rounds before reversing an initially reversed AB.
    # This deliberately retains its anchor-dependent Float32 rounding.
    expected[[1, 4], 0] = -0.11006712913513184
    expected[[1, 4], 2] = 0.1422818899154663
    expected[[1, 4], 4] = 0.26308727264404297
    result = registration.polygon_descriptors(xy)
    assert result["descriptors_per_star"] == 1
    np.testing.assert_array_equal(result["descriptors"], expected)
    np.testing.assert_array_equal(result["indices"], np.tile([0, 1, 3, 4, 2], (5, 1)))
    np.testing.assert_array_equal(result["scale"], np.full(5, 86))


def test_native_triangle_descriptor_dtype_and_canonical_vertices(cuda):
    xy = np.array([[0., 0.], [3., 0.], [0., 4.]])
    result = registration.triangle_descriptors(xy)
    assert result["descriptors"].dtype == np.float64
    assert result["descriptors_per_star"] == 1
    expected_bits = np.tile([4605380978949069210, 4604930618986332160], (3, 1)).astype(np.uint64)
    np.testing.assert_array_equal(result["descriptors"].view(np.uint64), expected_bits)
    np.testing.assert_array_equal(result["indices"], np.tile([1, 2, 0], (3, 1)))
    unique = registration.triangle_descriptors(xy, deduplicate=True, use_scale_differences=True)
    assert unique["descriptors"].shape == (1, 2)
    np.testing.assert_array_equal(unique["scale"], [12])


def test_native_triangle_equal_edges_and_canonical_dedup(cuda):
    # Native grid ties exercise ordered edge ties, neighbor pairs, and native
    # nonstable deduplication. Hashes cover all 107 accepted records, not samples.
    xy = np.array([(x, y) for y in range(4) for x in range(4)], dtype=np.float64)
    result = registration.triangle_descriptors(xy, deduplicate=True)
    assert result["raw_descriptor_count"] == 112
    assert result["descriptors"].shape == (107, 2)
    assert hashlib.sha256(result["descriptors"].tobytes()).hexdigest() == "496938840d9c02b0260ffa3dbf6b1b750601552f97d85122cc720405610cb9c8"
    assert hashlib.sha256(result["indices"].tobytes()).hexdigest() == "79091a1bf5ab77d855b560694a2ee685ddfe445dbf56826506fc8f9afde11777"


@pytest.mark.parametrize("reflect,expected", [
    (False, [[0.799996011148182, -0.6000053184322598, 13.001193473849947],
             [0.6000053184322599, 0.799996011148182, -8.003803856313905], [0., 0., 1.]]),
    (True, [[-0.7999861593329458, -0.6000184537793167, 13.001257641678544],
            [-0.6000184537793165, 0.7999861593329458, -7.999886482634879], [0., 0., 1.]]),
])
def test_native_rigid_engine_with_outliers(cuda, reflect, expected):
    # Native complete RANSAC engine RVAs 0x51d010/0x5236c0, transformation=3.
    # This distinguishes rigid SVD from similarity and projective fitting.
    t = np.arange(24, dtype=np.float64)
    reference = np.column_stack((t*t+5, (t*37) % 223+30))
    x = reference[:, 0]*(-1 if reflect else 1)
    y = reference[:, 1]
    source = np.column_stack((.8*x-.6*y+13, .6*x+.8*y-8))
    source[:, 0] += (t % 3-1)*.017
    source[:, 1] += (t % 5-2)*.023
    source[-6:] += [421., -217.]
    result = registration.fit_correspondences(reference, source,
                settings=registration.RegistrationSettings(rigid_transformations=True))
    np.testing.assert_array_equal(result["matrix"].view(np.uint64),
                                  np.array(expected).view(np.uint64))
    np.testing.assert_array_equal(np.flatnonzero(result["inlier_mask"]), np.arange(18))
    assert result["audit"]["summary"]["refinement_iterations"] == 0
    assert result["audit"]["summary"]["uncertainty"] == 0


@pytest.mark.parametrize("votes,expected", [
    ([[10, 9], [0, 8]], [[0, 0, 10, 9]]),
    ([[7, 10], [9, 8]], [[0, 1, 10, 7], [1, 0, 9, 8]]),
    ([[10, 9, 0], [1, 10, 0], [0, 0, 10]], [[2, 2, 10, 0], [1, 1, 10, 1], [0, 0, 10, 9]]),
    ([[0, 0]], []),
])
def test_native_mutual_vote_policy(cuda, votes, expected):
    # Native DLL finalizer and quality-sort oracle, not an inferred heuristic.
    result = _load_native().registration_vote_pairs(np.array(votes, dtype=np.int32))
    np.testing.assert_array_equal(result, np.array(expected, dtype=np.int32).reshape(-1, 4))


def test_native_nonstable_vote_tie_counterexample(cuda):
    votes = np.array([
        [0, 0, 0, 0, 0, 4], [4, 3, 1, 0, 4, 0], [0, 3, 4, 1, 3, 3],
        [3, 2, 3, 3, 0, 2], [0, 3, 0, 3, 4, 0], [3, 0, 0, 3, 0, 2],
    ], dtype=np.int32)
    expected = [[0, 5, 4, 0], [2, 2, 4, 3], [1, 4, 4, 4]]
    # A stable sort chooses source 0 for reference 1 and is observably wrong.
    np.testing.assert_array_equal(_load_native().registration_vote_pairs(votes), expected)


def test_native_descriptor_dedup_preserves_specific_float_instance(cuda):
    rng = np.random.default_rng(815730)
    xy = rng.uniform([0, 0], [9600, 6422], (192, 2))
    result = registration.polygon_descriptors(xy, deduplicate=True)
    assert result["raw_descriptor_count"] == 3840
    assert len(result["indices"]) == 3760
    np.testing.assert_array_equal(result["indices"][270], [13, 95, 167, 62, 70])
    assert result["raw_indices"][270] == 1908  # Native keeps this, not raw 1408.
    np.testing.assert_array_equal(result["descriptors"][270], np.array([
        .0028442740440368652, .145793616771698, .045902788639068604,
        .21799468994140625, 1.1843540668487549, -.18806612491607666,
    ], dtype=np.float32))


@pytest.mark.parametrize("matrix", [
    np.eye(3),
    np.array([[1., 0., 75.3], [0., 1., -18.2], [0., 0., 1.]]),
    np.array([[1.03, .07, 13.], [-.03, .95, -20.], [1e-5, -2e-5, 1.]]),
    np.array([[-1., 0., 2000.], [0., -1., 1500.], [0., 0., 1.]]),
])
def test_cuda_pairs_full_projective_with_outliers(cuda, matrix):
    rng = np.random.default_rng(287)
    xy = rng.uniform([0, 0], [2000, 1500], (120, 2))
    target = project(matrix, xy)
    target[-35:] = rng.uniform([-1000, -1000], [3000, 2500], (35, 2))
    result = registration.fit_correspondences(xy, target)
    np.testing.assert_allclose(project(result["matrix"], xy), project(matrix, xy), atol=2e-8, rtol=0)
    np.testing.assert_array_equal(result["inlier_mask"], np.arange(120) < 85)
    assert result["audit"]["matrix_direction"] == "reference_to_source"
    assert result["audit"]["backend"] == "cuda"
    assert not result["audit"]["native_runtime_required"]
    assert result["audit"]["summary"]["log_nfa"] < 0
    assert result["audit"]["wbpp_equivalence"] == "not_certified"


def test_gpu_polygon_matching_unknown_order_and_missing_stars(cuda):
    rng = np.random.default_rng(598)
    reference = rng.uniform([0, 0], [2000, 1500], (100, 2))
    H = np.array([[1.01, .03, 40.], [-.03, 1.01, 62.], [3e-6, -2e-6, 1.]])
    selected = rng.permutation(100)[:82]
    source = np.vstack([project(H, reference[selected]), rng.uniform(0, 1800, (12, 2))])
    result = registration.match_catalogs(reference, source)
    np.testing.assert_allclose(project(result["matrix"], reference), project(H, reference), atol=3e-8, rtol=0)
    assert result["inlier_mask"].sum() >= 65
    pairs = result["pair_indices"][result["inlier_mask"]]
    np.testing.assert_array_equal(selected[pairs[:, 1]], pairs[:, 0])
    assert len(np.unique(pairs[:, 1])) == len(pairs)


def test_reproducible_noisy_projective_fit(cuda):
    rng = np.random.default_rng(501)
    xy = rng.uniform(0, 4000, (300, 2))
    H = np.array([[.9, -.04, 130.], [.04, .9, -40.], [1e-5, 3e-6, 1.]])
    source = project(H, xy) + rng.normal(0, .03, (300, 2))
    source[260:] += 100
    first = registration.fit_correspondences(xy, source)
    second = registration.fit_correspondences(xy, source)
    np.testing.assert_array_equal(first["matrix"], second["matrix"])
    np.testing.assert_allclose(project(first["matrix"], xy[:260]), project(H, xy[:260]), atol=.03, rtol=0)
    assert .02 < first["audit"]["summary"]["rms"] < .06


@pytest.mark.parametrize("kind", ["insufficient", "collinear", "unrelated"])
def test_failure_never_returns_identity_success(cuda, kind):
    rng = np.random.default_rng(432)
    xy = rng.uniform(0, 4000, (40, 2))
    if kind == "insufficient":
        xy, target = xy[:7], xy[:7] + 2
    elif kind == "collinear":
        xy = np.c_[np.arange(40), np.arange(40) * 2.]
        target = xy + 2
    else:
        target = rng.uniform(0, 4000, (40, 2))
    with pytest.raises(registration.RegistrationError) as exc:
        registration.fit_correspondences(xy, target, settings=registration.RegistrationSettings(ransac_max_iterations=150))
    assert exc.value.audit["summary"]["success"] is False
    assert exc.value.code == "registration_failed"


@pytest.mark.parametrize("nr,ns,maximum,slot,expected", [
    (57, 74, 0, 2000, 71), (391, 120, 0, 2000, 150),
    (120, 391, 0, 2000, 150), (5000, 2400, 0, 2000, 2000),
    (57, 74, 50, 2000, 50), (57, 74, 100, 2000, 100),
    (9, 100, 0, 2000, 100), (10, 100, 0, 2000, 12),
    (391, 120, 0, 60, 60), (57, 74, 0, 60, 71),
])
def test_native_catalog_limit_thresholds(nr, ns, maximum, slot, expected):
    # Native integer truncation of 1.25*minimum; explicit maxStars bypasses it.
    assert registration._catalog_limit(nr, ns, maximum, slot) == expected


def test_cuda_automatic_catalog_limit_is_audited(cuda):
    rng = np.random.default_rng(987321)
    reference = rng.uniform([0, 0], [2000, 1500], (40, 2))
    source = np.vstack([reference + [15., -3.], rng.uniform(0, 2000, (30, 2))])
    result = registration.match_catalogs(reference, source)
    selection = result["audit"]["catalog_selection"]
    assert selection["reference_input"] == 40
    assert selection["source_input"] == 70
    assert selection["limit"] == 50
    assert selection["source_retained"] == 50
    assert result["pair_indices"][:, 1].max() < 50
    np.testing.assert_allclose(result["matrix"], [[1, 0, 15], [0, 1, -3], [0, 0, 1]], atol=1e-9)


@pytest.mark.parametrize("nr,ns,maximum,expected", [
    (57, 74, 0, [(71, 57, 71), (30, 30, 30), (15, 15, 15), (8, 8, 8)]),
    (391, 120, 0, [(150, 150, 120), (60, 60, 60), (30, 30, 30), (15, 15, 15), (8, 8, 8)]),
    (391, 120, 250, [(250, 250, 120)]),
    (5, 8, 0, [(8, 5, 8)]),
])
def test_native_catalog_retry_schedule(nr, ns, maximum, expected):
    assert list(registration._catalog_attempts(nr, ns, maximum)) == expected


def test_explicit_too_small_star_limit_has_scientific_failure_audit(cuda):
    xy = np.random.default_rng(431).uniform(0, 1000, (30, 2))
    with pytest.raises(registration.RegistrationError) as exc:
        registration.match_catalogs(xy, xy, settings=registration.RegistrationSettings(max_stars=3))
    assert len(exc.value.audit["catalog_attempts"]) == 1
    assert exc.value.audit["catalog_selection"]["reference_retained"] == 3


def test_native_real_homography_float64_exact(cuda):
    # Native SA 1.5.4.0, actual 2048x2048 calibrated LIGHT_H0001/0002.
    # Native outputData accepted coordinates are retained as a numerical oracle.
    reference = np.array([
        [1363.1964135175754, 482.5914349034351],
        [1338.7624046316857, 192.90275344302697],
        [1457.4568517126972, 381.70975927034044],
        [999.5343452041471, 509.8774448833871],
        [975.6629589279543, 563.593476209017],
        [656.2464651532999, 340.9685722127392],
        [1469.6817155772035, 442.8617140026878],
        [1077.2700994078768, 27.038024644290207],
        [1906.5153461440414, 224.66453400725575],
        [786.6666666666666, 284.66666666666663],
        [1507.3406679422285, 386.8846663230788],
        [1278.2320098770715, 286.7938309603293],
        [1713.6680719726835, 721.717625371559],
        [1967.8015262383817, 35.20387701591855],
        [1916.9675781631352, 601.1118902331008],
        [110.56297744318252, 1992.905909722364],
        [1907.0874762322262, 324.5474777741886],
        [474.1546601531508, 642.0117280251385],
        [1779.3479465901828, 619.4303286639913],
        [428.4205001131813, 1525.8779951023373],
        [106.3009842625507, 221.9699953466968],
        [252.86109053443738, 592.8610896619131],
        [368.27369923298517, 1155.5055418474706],
        [552.5691767305525, 968.3707784416254],
        [507.75990137496814, 1872.582471135068],
        [159.41379732299103, 1796.0628254861663],
        [1612.366921662633, 1073.4812793849278],
        [1172.2008894088642, 1500.212289908078],
        [161, 1663],
        [1904.4463693840296, 1568.2781097728673],
    ])
    source = np.array([
        [1362.3804287815249, 481.06334266375126],
        [1337.460758145905, 192.68776385996188],
        [1457.0686907794736, 381.5029524190717],
        [999.5114648327261, 509.9821534894797],
        [975.3866769617123, 563.2934120284136],
        [654.8507008410925, 340.58704106971],
        [1468.956516116281, 442.63660106660103],
        [1076.348553736709, 26.97973700781892],
        [1906.3420195876638, 224.36532324500496],
        [785.6612136579331, 285.76454502970387],
        [1506.5575855173856, 386.676893437425],
        [1277.231917376028, 285.5799771879784],
        [1711.91345232054, 722.6889797256384],
        [1967.008950964918, 35.01218734176588],
        [1915.6951215500592, 600.633075475545],
        [110.05527114800688, 1993.0939674717658],
        [1905.8240816202667, 323.90390322731145],
        [472.9738705603957, 641.7021869654468],
        [1778.909306074781, 619.0284291564433],
        [427.8226104246439, 1525.802275104772],
        [105.62486197783105, 221.87257850300674],
        [251.832253524544, 592.2532392289355],
        [367.42597146230116, 1155.2200974986274],
        [552.2756533531086, 968.5049581589947],
        [506.5586885592357, 1872.6940825115626],
        [159.02948884927542, 1795.9694795984922],
        [1611.6092405171257, 1073.0050629305567],
        [1171.672253099137, 1500.0535303064173],
        [161, 1663],
        [1904.2891106687407, 1567.2523604001647],
    ])
    expected = np.array([
        [1.0002035727217429, 0.00023376453653190356, -1.0096298228300418],
        [-0.00014105761266563075, 1.0000311290546542, -0.05753313716875401],
        [9.733573031134311e-08, -1.9277604151719528e-08, 1],
    ])
    result = registration.fit_correspondences(reference, source)
    np.testing.assert_array_equal(result["matrix"], expected)
    assert result["inlier_mask"].all()
    assert result["audit"]["summary"]["rms"] == 0.6364459836465498
    assert result["audit"]["summary"]["uncertainty"] == 0.49669285317867107
    assert result["audit"]["summary"]["leverage"] == 1.0274658718802605
    assert result["audit"]["summary"]["log_nfa"] == -140.05806036714776


@pytest.mark.parametrize("count", [0, 1, 2, 3, 4])
@pytest.mark.parametrize("low_role", ["reference", "source"])
def test_low_star_count_is_scientific_frame_failure(count, low_role, monkeypatch):
    def forbidden():
        pytest.fail("insufficient star preflight should not launch kernels")
    monkeypatch.setattr(registration, "_native", forbidden)
    low, enough = np.zeros((count, 2)), np.zeros((8, 2))
    reference, source = (low, enough) if low_role == "reference" else (enough, low)
    with pytest.raises(registration.RegistrationError) as exc:
        registration.match_catalogs(reference, source)
    assert exc.value.audit["detected_stars"] == count
    assert exc.value.audit["catalog_role"] == low_role
    assert exc.value.audit["failure_reason"] == "insufficient_detected_stars"
    assert exc.value.audit["summary"]["success"] is False
    json.dumps(exc.value.audit, allow_nan=False)



def test_tiny_coordinate_catalog_has_no_arbitrary_dlt_scale_cutoff(cuda):
    # The native DLT accepts nonzero finite fields at this scale. A historical
    # d0>1e-12 guard rejected these otherwise valid point correspondences.
    xy = np.random.default_rng(28003).uniform(0, 1e-14, (30, 2))
    matrix = np.array([[1.01, .02, 1e-14], [-.01, .99, -3e-15], [0., 0., 1.]])
    source = project(matrix, xy)
    result = registration.fit_correspondences(xy, source, settings=registration.RegistrationSettings(
        ransac_tolerance=1e-16,
    ))
    np.testing.assert_allclose(project(result["matrix"], xy), source, rtol=0, atol=1e-27)
    assert result["inlier_mask"].all()

# Portable fixtures from the real PI 1.9.5 SA/FI development oracles.
_DISTORTION_NATIVE_FIXTURE = {'reference': [[1907.3997248737946, 324.65599299533477], [1469.9266609374538, 442.9007815151533], [368.41077211725946, 1155.2627212669], [428.6971104788842, 1525.7750707709959], [1916.881303047884, 601.2367632001211], [1477.4201612571117, 1587.107188714661], [1186.8370736063623, 72.78452776158642], [1378.7181141527672, 1293.5782101034422], [159.58575882989157, 1796.1011745056003], [1532.9430408623127, 1251.0319461569961], [1338.665352073306, 192.82487605475495], [110.33437394342846, 1993.2775272194503], [1672.1069050270844, 1742.1199544773888], [1077.3553966401385, 27.372443347115478], [507.41733903574544, 1872.665058038525], [1612.4530464716572, 1073.3069637120395], [1967.8925925007895, 35.01878594111311], [1507.4332065286928, 386.99615779475243], [1688.5257547685974, 1769.24100249438], [1278.5043947171732, 286.4346620981473], [999.5663712217746, 510.34289731637006]], 'source': [[1468.9629206854886, 442.629313893272], [367.62126523813293, 1155.0963951695273], [427.97883065277006, 1525.640944841188], [1915.8838088584732, 600.8839584027346], [1476.6684729323356, 1586.8599004609466], [1988.0738159669518, 1057.4559664335386], [1790.7807169266077, 1765.4657915829503], [472.5123221968598, 641.8211450454703], [1377.8192481951664, 1293.4134261833665], [158.91542324056942, 1795.9116516577596], [121.44319070369455, 1718.2549510680435], [1135.4121300393417, 1221.6162733995113], [1116.5289752229758, 1792.4428970217814], [1242.8939373495884, 254.02130530902875], [1337.5407236395274, 192.59557671767098], [876.8518171230602, 1756.1427330370097], [552.2938871556885, 968.6671866315635], [1076.3038639124693, 27.21620251666972], [1171.8242452764296, 1499.6842145441976], [506.6585436309966, 1872.5852824364886], [1814.9542566470095, 1596.3296616996154], [1611.6624457233936, 1073.0155257529204], [560.9972287234915, 557.9966628110543], [1506.4420604197715, 386.67249884072504], [1966.837040806214, 34.74891769871693], [1938.292271058786, 1005.1549705183094], [8.45751435670105, 1780.9168860290804], [975.2537911039245, 563.2841591180735], [72.43566150096298, 930.9136426261844], [1202.4625065200773, 1668.2926708054695], [1671.731269161584, 353.858633832082], [1492.1591546699783, 1911.9244266242058], [720.9967890052193, 1549.0030701883345], [161.1669319280654, 1662.9280902896553], [1482.8967433960518, 1251.1230336410922]], 'bounds': [[1461.0, 435.0, 1478.0, 451.0], [360.0, 1147.0, 376.0, 1164.0], [420.0, 1517.0, 437.0, 1534.0], [1909.0, 593.0, 1924.0, 610.0], [1469.0, 1580.0, 1486.0, 1595.0], [1981.0, 1050.0, 1997.0, 1066.0], [1783.0, 1758.0, 1799.0, 1774.0], [465.0, 634.0, 482.0, 650.0], [1370.0, 1287.0, 1386.0, 1302.0], [151.0, 1789.0, 168.0, 1804.0], [114.0, 1710.0, 130.0, 1728.0], [1128.0, 1214.0, 1143.0, 1230.0], [1108.0, 1785.0, 1124.0, 1800.0], [1235.0, 247.0, 1251.0, 262.0], [1330.0, 185.0, 1346.0, 201.0], [869.0, 1749.0, 885.0, 1764.0], [545.0, 962.0, 561.0, 977.0], [1069.0, 21.0, 1084.0, 35.0], [1165.0, 1493.0, 1180.0, 1507.0], [500.0, 1866.0, 515.0, 1881.0], [1808.0, 1589.0, 1823.0, 1604.0], [1605.0, 1067.0, 1620.0, 1081.0], [556.0, 549.0, 568.0, 561.0], [1500.0, 380.0, 1515.0, 394.0], [1961.0, 29.0, 1973.0, 42.0], [1932.0, 999.0, 1946.0, 1013.0], [2.0, 1775.0, 16.0, 1789.0], [970.0, 557.0, 982.0, 571.0], [66.0, 925.0, 80.0, 938.0], [1196.0, 1663.0, 1210.0, 1675.0], [1666.0, 349.0, 1678.0, 360.0], [1486.0, 1906.0, 1499.0, 1918.0], [717.0, 1545.0, 725.0, 1553.0], [158.0, 1657.0, 165.0, 1667.0], [1479.0, 1248.0, 1487.0, 1255.0]], 'H': [[0.9997123501353735, 9.238041951054019e-05, -0.8563782385489528], [-0.0001783528724947964, 0.9997552279720305, 0.033083195963445174], [-8.394898236142235e-08, -8.247246109429125e-08, 1.0]], 'pairs': [[1, 0], [2, 1], [3, 2], [4, 3], [5, 4], [7, 8], [8, 9], [10, 14], [13, 17], [14, 19], [15, 21], [17, 23], [16, 24]], 'grid_hash': '2a1495d4ca0f1bcddb81149722ef0928c972a2b574ea5d8f2bf58eb1de126e35'}


def test_distortion_complete_real_catalog_fixture(cuda):
    f = _DISTORTION_NATIVE_FIXTURE
    result = registration.match_catalogs(f["reference"], f["source"],
        source_star_bounds=f["bounds"],
        settings=registration.RegistrationSettings(distortion_correction=True, max_stars=5))
    # WBPP ignores maxStars in distortion mode. Native PSF catalogs have 21/35
    # stars, so this also exercises the native distortion balancing threshold.
    assert result["audit"]["catalog_selection"]["source_retained"] == 35
    assert result["audit"]["catalog_selection"]["effective_max_stars"] == 0
    np.testing.assert_array_equal(result["matrix"].view(np.uint64), np.asarray(f["H"]).view(np.uint64))
    np.testing.assert_array_equal(result["distortion_pair_indices"], f["pairs"])
    audit = result["audit"]["distortion"]
    assert audit["converged"] and len(audit["iterations"]) == 3
    assert audit["matcher_tolerance"] == 3
    assert [i["retained"] for i in audit["iterations"]] == [13, 13, 13]
    grid = registration.distortion_grid(result["distortion_model"], reference_shape=(2048, 2048))
    # This exact grid reconstructs all 4,194,304 native registered pixels.
    assert hashlib.sha256(grid.tobytes()).hexdigest() == f["grid_hash"]
    reverse = registration.distortion_grid(result["distortion_model"], reference_shape=(2048, 2048), reverse=True)
    assert reverse.shape == grid.shape and np.isfinite(reverse).all()
    json.dumps(audit, allow_nan=False)


@pytest.mark.parametrize("bounds", [None, np.zeros((8, 3)), np.zeros((8, 4)), np.full((8, 4), np.nan)])
def test_distortion_requires_complete_valid_psf_bounds(bounds):
    with pytest.raises(ValueError):
        registration.match_catalogs(np.zeros((8, 2)), np.zeros((8, 2)),
            source_star_bounds=bounds,
            settings=registration.RegistrationSettings(distortion_correction=True))


def test_distortion_rejects_paired_only_entrypoint():
    with pytest.raises(ValueError, match="complete unpaired"):
        registration.fit_correspondences(np.zeros((8, 2)), np.zeros((8, 2)),
            settings=registration.RegistrationSettings(distortion_correction=True))

_FAST_NATIVE_FIXTURE = {'reference': [[420.009239320759, 259.99536583158516], [900.0083039473678, 579.991562902819], [580.0033683591337, 900.007088847316], [260.00572598816086, 580.0127564805543], [900.0057481598456, 259.99978561271524], [899.9950599686649, 739.9924422384082], [259.99523597484017, 900.0045455505286], [579.9945759750985, 580.0024300065426], [259.9955560584958, 260.0290973428806], [580.0049132442492, 260.0040473818851], [740.0121459953834, 579.9906270451092], [739.9946286777301, 739.9908839435668], [260.01827767390654, 419.9917707562207], [259.9742120998196, 739.990731354762], [419.9984100030165, 579.9954208602122], [739.9910100404228, 420.0118439815708], [740.0044085081174, 259.9897199097527], [419.99703751766236, 900.0041217336262], [739.996901278198, 899.9994144487196], [420.0113749100303, 740.0012735911652], [419.9983419549025, 420.00341227822844], [899.9919566173446, 420.00227049772116], [579.9947297321543, 419.9671912946091], [580.0111099235655, 740.0269980199274]], 'source': [[420.00924110016075, 259.99536801415627], [900.0083142991049, 579.9915584059208], [580.003364842705, 900.0070837325105], [260.0053144934588, 580.011837281307], [900.0057370753271, 259.9997875755987], [899.9913493240927, 739.9938548081665], [259.99523727951015, 900.0045487512895], [579.9945733976489, 580.0024286176462], [259.9955559104603, 260.02909767596043], [580.0049153877503, 260.00405029592577], [740.0121473142266, 579.9906267965314], [739.9946295673782, 739.9908914439847], [260.0182752256973, 419.9917665171143], [259.9742125673641, 739.9907366046186], [419.99840651494793, 579.9954229762617], [739.9910096606393, 420.01184390365654], [740.00440302482, 259.9897191429314], [419.997035484168, 900.0041283923234], [739.9969097714022, 899.9994128376972], [420.0113762107812, 740.0012771812376], [419.99833763076515, 420.0034100787907], [899.9768201905201, 420.00962540935365], [579.9947248857783, 419.9671972353281], [580.0182310175305, 740.0268588896096]], 'inverse_H': [1.0000139281412805, 1.1624090162438843e-06, -0.0030696216161908312, 1.2001779533517144e-05, 1.0000077438272938, -0.005834438473737772, 1.6980582284859543e-08, -9.311224159483948e-10, 0.9999999999533095], 'median_peak': [0.001043029478751123, 0.012871338054537773]}


def test_direct_homography_and_unnormalized_inverse_native_fixture(cuda):
    f = _FAST_NATIVE_FIXTURE
    result = registration.fit_homography(f["source"], f["reference"])
    expected = np.asarray(f["inverse_H"]).reshape(3, 3)
    np.testing.assert_array_equal(result["inverse_matrix"].view(np.uint64), expected.view(np.uint64))
    assert result["inverse_matrix"][2, 2] != 1  # Native preserves the inverse scale.
    metrics = np.array([np.median(result["residuals"]), np.max(result["residuals"])], dtype=np.float32)
    np.testing.assert_array_equal(metrics, np.asarray(f["median_peak"], dtype=np.float32))


_SA_GRID_DESCRIPTOR_FIXTURES = [{'xy': [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 1.0], [0.0, 2.0], [1.0, 2.0], [2.0, 2.0]], 'ids': [[2, 3, 1, 0, 4], [2, 6, 0, 3, 4], [2, 6, 0, 4, 5], [2, 6, 0, 5, 7], [8, 0, 5, 7, 6], [2, 3, 1, 0, 4], [3, 2, 4, 5, 1], [5, 3, 1, 4, 7], [5, 6, 1, 3, 7], [5, 6, 1, 8, 7], [5, 0, 2, 1, 4], [8, 0, 2, 5, 4], [0, 8, 3, 4, 2], [0, 8, 3, 7, 2], [6, 2, 8, 7, 3], [1, 6, 0, 3, 4], [6, 1, 7, 4, 3], [5, 6, 1, 3, 7], [2, 7, 1, 3, 5], [7, 2, 8, 5, 3], [5, 3, 1, 4, 7], [7, 0, 5, 4, 3], [2, 7, 0, 4, 5], [6, 2, 7, 4, 0], [2, 6, 0, 4, 8], [8, 1, 5, 2, 4], [1, 8, 4, 7, 5], [8, 3, 5, 1, 7], [7, 0, 5, 1, 3], [7, 0, 5, 6, 3], [0, 7, 3, 6, 4], [0, 8, 6, 7, 4], [0, 8, 6, 4, 1], [0, 8, 6, 1, 5], [2, 6, 1, 5, 8], [3, 8, 6, 7, 4], [3, 8, 6, 7, 5], [1, 8, 3, 7, 5], [0, 5, 3, 7, 1], [5, 0, 2, 1, 7], [7, 2, 8, 5, 4], [6, 2, 8, 7, 4], [2, 6, 1, 4, 8], [2, 6, 1, 3, 8], [0, 8, 6, 3, 1]], 'bits': [[1045220556, 1058642330, 1053609164, 1067030938, 1061997773, 1053609164], [621621554, 1065353216, 1056964608, 1065353216, 1056964608, 1056964608], [621621554, 1065353216, 1056964608, 1056964608, 1056964608, 0], [621621554, 1065353216, 1056964608, 0, 1065353216, 1056964608], [0, 1056964608, 1056964608, 0, 1065353216, 0], [1045220557, 1058642330, 1053609165, 1067030938, 1061997773, 1053609165], [1045220556, 1058642330, 1053609164, 1067030938, 1061997773, 1053609164], [0, 1065353216, 1056964608, 1056964608, 1065353216, 0], [3201092813, 1061997773, 1053609165, 1067030938, 1061997773, 1053609165], [3201092813, 1061997773, 1058642330, 3192704205, 1061997773, 1053609165], [3192704205, 1058642330, 1053609165, 1061997773, 1058642330, 1045220557], [0, 1065353216, 0, 1056964608, 1056964608, 1056964608], [613232946, 1056964608, 1056964608, 1056964608, 1065353216, 0], [613232946, 1056964608, 1056964608, 1065353216, 1065353216, 0], [0, 1065353216, 0, 1056964608, 1056964608, 0], [3192704208, 1058642330, 1053609164, 1061997773, 1058642330, 1045220556], [3192704205, 1058642330, 1053609165, 1061997773, 1058642330, 1045220557], [3201092812, 1061997773, 1053609164, 1067030938, 1061997773, 1053609164], [3192704208, 1058642330, 1045220556, 1068708659, 1058642330, 1045220556], [3192704205, 1058642330, 1053609165, 1061997773, 1061997773, 3201092813], [0, 1065353216, 1056964608, 1056964608, 1065353216, 0], [3201092813, 1061997773, 1045220557, 1058642330, 1061997773, 1053609165], [3201092812, 1067030938, 1053609164, 1061997773, 1058642330, 1045220556], [0, 1056964608, 1056964608, 1056964608, 1065353216, 0], [621621554, 1065353216, 1056964608, 1056964608, 1065353216, 0], [1045220557, 1058642330, 1053609165, 1067030938, 1061997773, 1053609165], [1045220556, 1058642330, 1053609164, 1067030938, 1061997773, 1053609164], [3192704205, 1058642330, 1045220557, 1068708659, 1058642330, 1045220557], [3201092813, 1061997773, 1053609165, 1067030938, 1061997773, 1053609165], [3201092813, 1061997773, 1058642330, 3192704205, 1061997773, 1053609165], [1045220556, 1058642330, 1053609164, 1067030938, 1061997773, 1053609164], [621621554, 1065353216, 1056964608, 1065353216, 1056964608, 1056964608], [621621554, 1065353216, 1056964608, 1056964608, 1056964608, 0], [621621554, 1065353216, 1056964608, 0, 1065353216, 1056964608], [0, 1056964608, 1056964608, 0, 1065353216, 0], [3192704208, 1058642330, 1053609164, 1061997773, 1058642330, 1045220556], [3192704208, 1058642330, 1053609164, 1061997773, 1067030938, 1053609164], [3201092812, 1061997773, 1053609164, 1067030938, 1061997773, 1053609164], [3192704208, 1058642330, 1045220556, 1068708659, 1058642330, 1045220556], [3192704205, 1058642330, 1053609165, 1061997773, 1061997773, 3201092813], [3192704205, 1058642330, 1053609165, 1061997773, 1058642330, 1045220557], [0, 1065353216, 0, 1056964608, 1056964608, 1056964608], [613232946, 1056964608, 1056964608, 1056964608, 1065353216, 0], [613232946, 1056964608, 1056964608, 1065353216, 1065353216, 0], [0, 1065353216, 0, 1056964608, 1056964608, 0]], 'scales': [2, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3]}, {'xy': [[1.0, 1.0], [1.0, 0.0], [0.0, 1.0], [2.0, 1.0], [1.0, 2.0]], 'ids': [[3, 2, 1, 0, 4], [3, 2, 1, 0, 4], [1, 4, 2, 0, 3], [4, 1, 3, 0, 2], [2, 3, 4, 0, 1]], 'bits': [[0, 1065353216, 1056964608, 1056964608, 1065353216, 0], [0, 1065353216, 1056964608, 1056964608, 1065353216, 0], [621621554, 1065353216, 1056964608, 1056964608, 1065353216, 0], [0, 1065353216, 1056964608, 1056964608, 1065353216, 0], [621621554, 1065353216, 1056964608, 1056964608, 1065353216, 0]], 'scales': [2, 2, 2, 2, 2]}]

@pytest.mark.parametrize("fixture", _SA_GRID_DESCRIPTOR_FIXTURES)
def test_native_polygon_equal_longest_and_orientation_boundary(cuda, fixture):
    result = registration.polygon_descriptors(fixture["xy"])
    np.testing.assert_array_equal(result["indices"], fixture["ids"])
    np.testing.assert_array_equal(result["descriptors"].view(np.uint32), fixture["bits"])
    np.testing.assert_array_equal(result["scale"], fixture["scales"])
