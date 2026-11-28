"""Per-call II workspace ownership, active tile geometry and CUDA parity."""
from types import SimpleNamespace

import numpy as np
import pytest

from glass.engine import wbpp_final_integration as final, wbpp_gpu


def _fake_backend(monkeypatch, *, fail_at=None, persistent=True):
    contexts, legacy_calls = [], []

    def output(samples, override):
        shape = samples.shape[1:]
        return {"pixels": samples[0].copy(), "coverage": np.full(shape, len(samples), np.uint32),
                "rejection_low": np.zeros(shape, np.float32), "rejection_high": np.zeros(shape, np.float32),
                "rejection_masks": np.zeros(samples.shape, np.uint8),
                "counts": {"range_low_samples": shape[0] * shape[1]},
                "minimum": float(samples.min()), "maximum": float(samples.max())}

    class Workspace:
        def __init__(self, models, weights, thresholds, iterations, width, height, rows, options, **metadata):
            self.config = (models, weights.copy(), thresholds.copy(), iterations.copy(), width, height, rows, options.copy(), metadata)
            self.calls, self.closed = [], False
            contexts.append(self)

        def integrate_tile(self, samples, origin_y, *, rejection_override):
            assert not self.closed
            assert samples.flags.c_contiguous
            self.calls.append((samples.shape, origin_y, None if rejection_override is None else rejection_override.copy()))
            if fail_at is not None and len(self.calls) == fail_at:
                raise RuntimeError("injected workspace failure")
            return output(samples, rejection_override)

        def info(self):
            return {"closed": self.closed, "tile_calls": len(self.calls), "allocation_count": 20,
                    "coefficient_uploads": 0, "rejection_scratch_buffers": 0}

        def close(self):
            self.closed = True

    def legacy(samples, *args, **kwargs):
        legacy_calls.append(samples.shape)
        return output(samples, kwargs.get("rejection_override"))

    def rescale(samples, minimum, maximum):
        assert all(context.closed for context in contexts)
        return np.float32(samples / np.float32(maximum))

    native = SimpleNamespace(
        cuda_final_integration=True, cuda_expanded_integration=True,
        final_integration_weights=lambda raw, minimum, pedestals, dn16: {
            "normalized_weights": np.ones(len(raw)), "selected": np.ones(len(raw), np.uint8),
            "normalized_pedestals": np.zeros(len(raw))},
        final_integration_expanded_tile=legacy,
        final_expand_rejection_flags=lambda flags, **kwargs: flags + np.uint8(1),
        final_integration_rescale=rescale,
    )
    if persistent:
        native.create_final_integration_workspace = Workspace
    monkeypatch.setattr(wbpp_gpu, "_backend", lambda: native)
    return contexts, legacy_calls


def test_cpu_workspace_created_once_handles_partial_tile_and_closes(monkeypatch):
    contexts, legacy = _fake_backend(monkeypatch)
    samples = np.full((3, 5, 7), .2, np.float32)
    result = final.integrate_gpu(samples, [None] * 3, [1.] * 3, tile_rows=2,
        normalization="none", wbpp_parameters={"rejection": "none"})
    assert len(contexts) == 1 and not legacy
    assert [(shape, y) for shape, y, _ in contexts[0].calls] == [
        ((3, 2, 7), 0), ((3, 2, 7), 2), ((3, 1, 7), 4)]
    assert contexts[0].closed
    assert result.audit["workspace"]["tile_calls"] == 3
    np.testing.assert_array_equal(result.pixels, samples[0])


def test_cpu_default_local_profile_also_uses_one_workspace(monkeypatch):
    contexts, legacy = _fake_backend(monkeypatch)
    final.integrate_gpu(np.full((3, 5, 7), .2, np.float32), [None] * 3, [1.] * 3, tile_rows=2)
    assert len(contexts) == 1 and not legacy
    assert contexts[0].config[7]["output_normalization"] == 0
    assert contexts[0].closed


def test_cpu_large_scale_second_pass_reuses_context_with_explicit_overrides(monkeypatch):
    contexts, legacy = _fake_backend(monkeypatch)
    samples = np.full((3, 5, 7), .2, np.float32)
    result = final.integrate_gpu(samples, [None] * 3, [1.] * 3, tile_rows=2,
        normalization="none", wbpp_parameters={"largeScaleClipHigh": True})
    assert len(contexts) == 1 and not legacy and len(contexts[0].calls) == 6
    assert all(override is None for _, _, override in contexts[0].calls[:3])
    for shape, _, override in contexts[0].calls[3:]:
        assert override.shape == shape
        np.testing.assert_array_equal(override, 1)
    assert result.audit["counts"] == result.audit["rejection_pass_counts"] == {"range_low_samples": 35}
    assert contexts[0].closed


def test_cpu_large_scale_expansion_error_also_releases_workspace(monkeypatch):
    contexts, _ = _fake_backend(monkeypatch)

    def fail(*args, **kwargs):
        raise RuntimeError("injected expansion failure")

    monkeypatch.setattr(wbpp_gpu._backend(), "final_expand_rejection_flags", fail)
    with pytest.raises(RuntimeError, match="injected expansion failure"):
        final.integrate_gpu(np.full((3, 5, 7), .2, np.float32), [None] * 3, [1.] * 3,
                            normalization="none", tile_rows=2, wbpp_parameters={"largeScaleClipHigh": True})
    assert len(contexts) == 1 and contexts[0].closed


def test_cpu_tile_failure_releases_call_workspace(monkeypatch):
    contexts, _ = _fake_backend(monkeypatch, fail_at=2)
    with pytest.raises(RuntimeError, match="injected workspace failure"):
        final.integrate_gpu(np.full((3, 5, 7), .2, np.float32), [None] * 3, [1.] * 3,
                            normalization="none", tile_rows=2)
    assert len(contexts) == 1 and contexts[0].closed


def test_cpu_workspace_lifetime_does_not_cross_integrations(monkeypatch):
    contexts, _ = _fake_backend(monkeypatch)
    for value in (.2, .3):
        final.integrate_gpu(np.full((3, 3, 5), value, np.float32), [None] * 3, [1.] * 3,
                            normalization="none", tile_rows=2)
    assert len(contexts) == 2 and all(context.closed for context in contexts)


def test_cpu_workspace_is_released_before_output_rescale(monkeypatch):
    contexts, _ = _fake_backend(monkeypatch)
    final.integrate_gpu(np.full((3, 3, 5), 1.2, np.float32), [None] * 3, [1.] * 3,
                        normalization="none", tile_rows=1)
    assert len(contexts) == 1 and contexts[0].closed


def test_cpu_older_stateless_backend_remains_supported(monkeypatch):
    contexts, legacy = _fake_backend(monkeypatch, persistent=False)
    final.integrate_gpu(np.full((3, 5, 7), .2, np.float32), [None] * 3, [1.] * 3,
                        normalization="none", tile_rows=2)
    assert not contexts and legacy == [(3, 2, 7), (3, 2, 7), (3, 1, 7)]


@pytest.fixture
def native():
    backend = wbpp_gpu._backend()
    if not hasattr(backend, "create_final_integration_workspace"):
        pytest.skip("persistent ImageIntegration workspace is not built")
    return backend


def _arguments(method=1, frames=20, width=7, height=9, rows=4):
    names = {0: "none", 1: "gesd", 2: "percentile", 3: "winsorized", 4: "sigma", 5: "linear_fit", 6: "rcr"}
    thresholds, iterations = final._thresholds(frames, .3, .05, names[method])
    models = [{"scaling": np.full((2, 3), 1.02 + i / 1000),
               "offset": np.full((2, 3), .001 * i), "bias": 0., "global_scale": 1.,
               "global_target": 0., "global_reference": 0.} for i in range(frames)]
    return (models, np.linspace(.2, 1., frames), thresholds, iterations, width, height, rows,
            {"rejection": method, "return_rejection_masks": True})


def _stateless(native, args, samples, y, override=None):
    models, weights, thresholds, iterations, _, height, _, options = args
    return native.final_integration_expanded_tile(samples, models, weights, thresholds, iterations,
        height, y, options, rejection_override=override)


def _equal_tiles(actual, expected):
    assert actual.keys() == expected.keys()
    for name in actual:
        if isinstance(actual[name], np.ndarray):
            np.testing.assert_array_equal(actual[name], expected[name], err_msg=name)
        else:
            assert actual[name] == expected[name], name


@pytest.mark.parametrize("method", range(7))
def test_gpu_workspace_full_partial_full_matches_stateless_and_reuses_allocations(native, method):
    args = _arguments(method)
    rng = np.random.default_rng(3784)
    source = rng.uniform(.1, .3, (20, 9, 7)).astype(np.float32)
    source[:4, :4, :3] = 0
    source[-1, :4, 3:5] = .95
    workspace = native.create_final_integration_workspace(*args)
    initial = workspace.info()
    assert initial["coefficient_uploads"] == 40
    assert initial["rejection_scratch_buffers"] == (2 if method in (3, 5, 6) else 0)
    try:
        for y, rows in [(0, 4), (4, 1), (5, 4), (0, 2)]:
            tile = np.ascontiguousarray(source[:, y:y + rows])
            actual = workspace.integrate_tile(tile, y)
            _equal_tiles(actual, _stateless(native, args, tile, y))
            assert workspace.info()["allocation_count"] == initial["allocation_count"]
            assert workspace.info()["allocated_bytes"] == initial["allocated_bytes"]
            assert workspace.info()["coefficient_uploads"] == 40
    finally:
        workspace.close()
    assert workspace.info()["closed"] and workspace.info()["allocated_bytes"] == 0


def test_gpu_workspace_override_pass_and_next_tile_reset_masks_and_counters(native):
    args = _arguments()
    source = np.full((20, 4, 7), .2, np.float32)
    workspace = native.create_final_integration_workspace(*args)
    try:
        override = np.full(source.shape, 2, np.uint8)
        _equal_tiles(workspace.integrate_tile(source, 0, override), _stateless(native, args, source, 0, override))
        partial = np.ascontiguousarray(source[:, :1])
        _equal_tiles(workspace.integrate_tile(partial, 4), _stateless(native, args, partial, 4))
        _equal_tiles(workspace.integrate_tile(source, 5), _stateless(native, args, source, 5))
    finally:
        workspace.close()


@pytest.mark.parametrize("invalid", ["shape", "origin", "origin_type", "override", "nonfinite"])
def test_gpu_workspace_any_tile_error_invalidates_and_close_is_idempotent(native, invalid):
    workspace = native.create_final_integration_workspace(*_arguments())
    samples, y, override = np.full((20, 4, 7), .2, np.float32), 0, None
    if invalid == "shape":
        samples = samples[:, :, :6].copy()
    elif invalid == "origin":
        y = 8
    elif invalid == "origin_type":
        y = "not-an-integer"
    elif invalid == "override":
        override = np.zeros((20, 1, 7), np.uint8)
    else:
        samples[0, 0, 0] = np.nan
    with pytest.raises((TypeError, ValueError, RuntimeError)):
        workspace.integrate_tile(samples, y, override)
    assert workspace.info()["closed"]
    with pytest.raises(RuntimeError, match="closed or invalid"):
        workspace.integrate_tile(np.full((20, 1, 7), .2, np.float32), 0)
    workspace.close()
    workspace.close()


def test_gpu_workspace_snapshots_fixed_tables_and_coefficients_at_creation(native):
    # The threshold generator deliberately caches readonly arrays. Supply
    # mutable caller-owned copies to exercise mutation after device upload.
    args = tuple(value.copy() if isinstance(value, np.ndarray) else value for value in _arguments())
    frozen = tuple([{key: value.copy() if isinstance(value, np.ndarray) else value for key, value in model.items()}
                    for model in args[0]] if i == 0 else value.copy() if hasattr(value, "copy") else value
                   for i, value in enumerate(args))
    workspace = native.create_final_integration_workspace(*args)
    args[0][0]["scaling"][:] = 10
    args[1][:] = 7
    args[2][:] = 0
    args[3][:] = 0
    args[-1]["rejection"] = 0
    try:
        samples = np.full((20, 2, 7), .2, np.float32)
        samples[-1] = .9
        _equal_tiles(workspace.integrate_tile(samples, 0), _stateless(native, frozen, samples, 0))
    finally:
        workspace.close()
