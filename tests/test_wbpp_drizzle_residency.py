"""CPU-only scheduling, source lifetime and bounded geometry checks."""
import weakref
from types import SimpleNamespace

import numpy as np
import pytest

from glass.engine import wbpp_drizzle_integration as di
from glass.wbpp_independent_drizzle import NormalizedDrizzleSources


class FakeWorkspace:
    def __init__(self, shape, *, fail=False):
        self.shape = shape
        self.calls = []
        self.frames = 0
        self.closed = False
        self.fail = fail

    def begin_frame(self, image, matrix, norms, mask, cfa, a, b, options):
        self.calls.append(("begin", float(image.flat[0])))
        self.next_row = 0

    def accumulate_rows(self, vertices, centers, edges, start, rows):
        assert start == self.next_row
        if self.fail:
            raise RuntimeError("injected chunk failure")
        self.next_row += rows
        self.calls.append(("rows", start, rows))

    def end_frame(self):
        assert self.next_row == self.shape[1]
        self.frames += 1

    def finalize(self, shrink, truncate):
        return {"pixels": np.zeros(self.shape, np.float32), "weights": np.zeros(self.shape, np.float32)}

    def info(self):
        return {"frames": self.frames, "downloaded_bytes": int(np.prod(self.shape)) * 8}

    def close(self):
        self.closed = True


def fake_backend(monkeypatch, *, fail=False):
    instances = []

    def create(c, h, w, budget):
        workspace = FakeWorkspace((c, h, w), fail=fail)
        instances.append(workspace)
        return workspace

    def forbidden(*args):
        raise AssertionError("resident path must not call legacy host accumulator functions")

    monkeypatch.setattr(di, "_backend", lambda: SimpleNamespace(
        create_drizzle_workspace=create, drizzle_accumulate=forbidden, drizzle_finalize=forbidden,
    ))
    return instances


def test_source_transport_is_lazy_and_closes_each_mapping(tmp_path):
    paths = []
    for i in range(4):
        p = tmp_path / f"{i}.npy"
        np.save(p, np.full((4, 5), i / 10, np.float32))
        paths.append(p)
    mapped = []

    def identity(a):
        mapped.append(a)
        return a

    sources = NormalizedDrizzleSources(paths, identity)
    assert not mapped
    assert len(sources) == 4
    image = sources[2]
    assert mapped[0]._mmap.closed
    np.testing.assert_array_equal(image, np.full((4, 5), 0.2, np.float32))
    assert sources.info()["loaded_frames"] == 1
    assert sources.info()["kept_normalized_frames"] == 0
    assert len(sources[1:3]) == 2
    assert len(mapped) == 1


def test_source_mapping_closes_when_normalizer_fails(tmp_path):
    path = tmp_path / "frame.npy"
    np.save(path, np.ones((4, 5), np.uint16))
    seen = []

    def fail(a):
        seen.append(a)
        raise ValueError("read boundary failure")

    with pytest.raises(ValueError, match="read boundary"):
        NormalizedDrizzleSources([path], fail)[0]
    assert seen[0]._mmap.closed


def test_normalizer_receives_original_uint16_codes(tmp_path):
    path = tmp_path / "raw.npy"
    expected = np.array([[0, 1, 32768, 65535]], np.uint16)
    np.save(path, expected)
    observed = []

    def normalize(a):
        observed.append(np.array(a))
        return np.zeros(a.shape, np.float32)

    NormalizedDrizzleSources([path], normalize)[0]
    np.testing.assert_array_equal(observed[0], expected)
    assert observed[0].dtype == np.uint16


def test_resident_reads_each_frame_once_and_releases_before_next(monkeypatch):
    instances = fake_backend(monkeypatch)

    class Sources:
        def __init__(self):
            self.previous = None
            self.indices = []

        def __len__(self):
            return 200

        def __getitem__(self, index):
            assert self.previous is None or self.previous() is None
            self.indices.append(index)
            image = np.full((9, 11), index / 200, np.float32)
            self.previous = weakref.ref(image)
            return image

    images = Sources()
    result = di.integrate_drizzle_gpu(images, np.repeat(np.eye(3)[None], 200, axis=0), geometry_rows=4)
    assert images.indices == list(range(200))
    assert instances[0].closed and instances[0].frames == 200
    assert result.audit["memory"]["resident"]
    assert [x for x in instances[0].calls if x[0] == "rows"][:3] == [("rows", 0, 4), ("rows", 4, 4), ("rows", 8, 1)]


def test_workspace_closes_on_chunk_failure(monkeypatch):
    instances = fake_backend(monkeypatch, fail=True)
    with pytest.raises(RuntimeError, match="injected"):
        di.integrate_drizzle_gpu([np.ones((4, 5), np.float32)] * 3, np.repeat(np.eye(3)[None], 3, axis=0))
    assert instances[0].closed


@pytest.mark.parametrize("fast", [False, True])
def test_sixty_one_mp_scale_two_geometry_is_bounded(fast):
    plan = di.drizzle_memory_requirements((7680, 8000), (7680, 8000), config=di.DrizzleConfig(scale=2, use_lut=fast))
    assert plan["geometry_chunk_bytes"] <= 64 * 1024**2
    assert plan["minimum_stage_reserve_bytes"] < 4 * 1024**3
    assert plan["full_geometry_bytes_avoided"] > 7 * 1024**3


@pytest.mark.parametrize("layout", ["grid", "quads", "fast"])
def test_geometry_slices_keep_global_row_identity(layout):
    empty = np.empty(0, np.float64)
    vertices = np.arange(6 * 8 * 2).reshape(6, 8, 2) if layout == "grid" else np.arange(5 * 7 * 8).reshape(5, 7, 4, 2) if layout == "quads" else empty
    centers = np.arange(5 * 7 * 2).reshape(5, 7, 2) if layout == "fast" else empty
    chunks = list(di._geometry_chunks(vertices, centers, centers, height=5, rows=2))
    assert [(start, stop) for start, stop, _ in chunks] == [(0, 2), (2, 4), (4, 5)]
    for start, stop, chunk in chunks:
        key = "source_centers" if layout == "fast" else "source_vertices"
        original = centers if layout == "fast" else vertices
        assert np.shares_memory(chunk[key], original)
        np.testing.assert_array_equal(chunk[key], original[start:stop + (layout == "grid")])


@pytest.mark.parametrize("key,value", [("resident", 1), ("geometry_rows", 0), ("geometry_rows", True), ("device_budget_bytes", -1)])
def test_bad_residency_configuration_fails_before_cuda(monkeypatch, key, value):
    monkeypatch.setattr(di, "_backend", lambda: pytest.fail("CUDA must not be requested"))
    with pytest.raises(ValueError):
        di.integrate_drizzle_gpu([], [], **{key: value})


@pytest.mark.parametrize("scale", [1, 2, 3, 4])
@pytest.mark.parametrize("fast", [False, True])
def test_tps_row_blocks_preserve_full_query_coordinates(monkeypatch, scale, fast):
    from glass.engine import wbpp_registration_gpu as registration
    from glass.engine import wbpp_warp_gpu as warp

    nodes = np.zeros((3, 3, 2), np.float64)
    grids = []

    def grid(model, *, reference_shape):
        grids.append(reference_shape)
        return nodes

    monkeypatch.setattr(registration, "distortion_grid", grid)
    monkeypatch.setattr(warp, "interpolate_grid_points", lambda nodes, xy, **kw: xy.copy())
    monkeypatch.setattr(di, "_backend", lambda: SimpleNamespace(
        drizzle_offset_coordinates=lambda xy, x, y: xy + [x, y]))
    config = di.DrizzleConfig(scale=scale, use_lut=fast)
    whole = di.distortion_geometry_gpu({}, reference_shape=(7, 9), config=config, grid=nodes)
    chunks = list(di.iter_distortion_geometry_gpu({}, reference_shape=(7, 9), config=config, rows=3))
    assert grids == [(7, 9)]
    for key in whole:
        np.testing.assert_array_equal(np.concatenate([chunk[key] for _, _, chunk in chunks]), whole[key])


@pytest.mark.parametrize("fast", [False, True])
def test_exact_drizzle_caches_are_planned_inside_the_stage_workspace(fast):
    plan = di.drizzle_memory_requirements((6422, 9600), (6422, 9600), config=di.DrizzleConfig(scale=2, use_lut=fast))
    # Fast mode keeps one overlap table of (4 + 101*101*91*11*9) doubles for the job.
    assert plan["overlap_lut_bytes"] == ((4 + 101 * 101 * 91 * 11 * 9) * 8 if fast else 0)
    assert 0 < plan["ln_row_cache_bytes"] <= plan["geometry_evaluation_reserve_bytes"]
    assert plan["transient_workspace_bytes"] + plan["persistent_output_bytes"] == plan["workspace_bytes_excluding_borrowed_source"]
    assert plan["workspace_bytes_excluding_borrowed_source"] >= plan["accumulator_bytes"] + plan["overlap_lut_bytes"]
