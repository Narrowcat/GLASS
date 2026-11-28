import copy
import pytest
from glass.engine.wbpp_job_runtime import operator_workspace_cap

from glass import wbpp_independent_store as store
from glass.engine.wbpp_frame_store import CapacityError


def calibration_plan():
    return dict(workspace_budget_bytes=3947773952, persistent_prepared_master_bytes=739814400,
                target_transient_output_upper_bound_bytes=739814400,
                cosmetic_persistent_upper_bound_bytes=0, cosmetic_prepare_peak_extra_bytes=0)


def test_calibration_small_card_charges_disjoint_peaks_and_enforces_pool():
    p = calibration_plan()
    inputs, cap = 4 * 246604800, 3599761408
    reserved, pool = store._calibration_admission(p, inputs, cap)
    assert reserved + inputs + 16 * 1024**2 == cap
    assert reserved - pool == max(2 * p["persistent_prepared_master_bytes"],
        p["persistent_prepared_master_bytes"] + p["target_transient_output_upper_bound_bytes"])
    assert pool > 749064280  # observed full35 calibration scratch; not a universal minimum


def test_calibration_roomy_card_preserves_original_plan():
    p = calibration_plan()
    assert store._calibration_admission(p, 4 * 246604800, 12 * 1024**3) == (6167217152, 3947773952)


def test_calibration_impossible_persistent_state_fails_before_native():
    with pytest.raises(CapacityError):
        store._calibration_admission(calibration_plan(), 4 * 246604800, 1024**3)


def test_measurement_keeps_scientific_controls_and_only_bounds_enforced_caps():
    p = dict(workspace_limits=dict(statistics=7958462464, detector=5542475776, psf=543850496,
        summary=4194304, detector_candidates=536870912, psf_candidates=536870912),
        normalization_output_bytes=0, reserve_bytes=7958462464, maximum_fits_for_admission=24576)
    before = copy.deepcopy(p)
    cap, inputs = 3599761408, 246604800
    small = store._measurement_admission(p, inputs, cap)
    assert p == before
    assert small["reserve_bytes"] + inputs == cap
    assert small["maximum_fits_for_admission"] == 24576
    assert small["workspace_limits"]["statistics"] == cap - inputs
    assert small["workspace_limits"]["psf"] == p["workspace_limits"]["psf"]
    assert store._measurement_admission(p, inputs, 16 * 1024**3) is p


def test_measurement_normalization_and_committed_reservations_stay_charged():
    p = dict(workspace_limits=dict(statistics=900, detector=800, psf=700, summary=50,
        detector_candidates=750, psf_candidates=600), normalization_output_bytes=200,
        reserve_bytes=1100, maximum_fits_for_admission=100)
    small = store._measurement_admission(p, 100, 1000)
    assert small["reserve_bytes"] == 900
    assert small["workspace_limits"]["detector_candidates"] == 700
    with pytest.raises(CapacityError):
        store._measurement_admission(p, 100, 300)


def test_operator_native_cap_keeps_laptop_detector_and_input_in_physical_quota():
    class Budget:
        gpu_budget_bytes = 4630511616
        def budget_info(self):
            return dict(gpu_budget_bytes=self.gpu_budget_bytes)
    cap = operator_workspace_cap(Budget(), 5542475776, input_bytes=246604800)
    assert cap == 4383906816
    assert cap + 246604800 == Budget.gpu_budget_bytes
    assert operator_workspace_cap(Budget(), 1024**3, input_bytes=246604800) == 1024**3


def test_operator_cap_counts_pending_workspaces_once_and_protected_outputs():
    class Budget:
        gpu_budget_bytes = 1000
        def budget_info(self):
            return dict(gpu_budget_bytes=1000, gpu_workspace_bytes=200,
                        gpu_pending_workspace_bytes=100, gpu_pending_retirement_bytes=150,
                        gpu_producer_bytes=50)
    assert operator_workspace_cap(Budget(), 900, input_bytes=100, output_bytes=100) == 500
    with pytest.raises(CapacityError):
        operator_workspace_cap(Budget(), 900, input_bytes=800)


def test_next_operator_waits_for_ended_workspace_instead_of_false_small_cap(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    import threading
    import numpy as np
    from tests.test_wbpp_frame_store import make_store, device_frame

    store = make_store(tmp_path, gpu_budget_bytes=1024)
    gate, waiting = threading.Event(), threading.Event()
    source = device_frame(store, "pending", np.ones((2, 2), np.float32))
    tensor = store._backend.last
    tensor.consumer_gate = gate
    original_wait = store._wait
    def observed_wait():
        waiting.set()
        original_wait()
    store._wait = observed_wait
    try:
        with store.workspace(900, "completed-previous-operator") as lease:
            lease.track(tensor)
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(operator_workspace_cap, store, 900, input_bytes=100)
            try:
                assert waiting.wait(2)
                assert not future.done()
                # The previous cap is still honestly charged while waiting;
                # the next cap must not be prematurely narrowed to 24 bytes.
                assert store.budget_info()["gpu_pending_workspace_bytes"] == 900
                assert store.capacity_snapshot()["gpu_available_bytes"] == 108
            finally:
                gate.set()
            assert future.result(2) == 900
        assert store.budget_info()["gpu_pending_workspace_bytes"] == 0
        assert store.status(source)["device_resident"]
    finally:
        gate.set()
        store.close()
