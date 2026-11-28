"""Construction temporaries must yield capacity before the next frame runs."""
from types import SimpleNamespace

import numpy as np
import pytest

from glass.wbpp_independent_store import _Context
from glass.engine.wbpp_frame_store import CapacityError, FrameKey, FrameSpec
from tests.test_wbpp_frame_store import make_store


def test_construction_peak_is_released_but_persistent_state_and_tail_stay_charged(tmp_path):
    with make_store(tmp_path, gpu_budget_bytes=780, ram_budget_bytes=240) as store:
        image = np.zeros(15, np.float32)
        anchor = store.publish_host(FrameKey('reference', 0, 'test'), image)
        during = []

        def factory(images):
            during.append(store.budget_info())
            assert images['reference'].nbytes == 60
            return SimpleNamespace(close=lambda: None)

        context = _Context(SimpleNamespace(store=store), 'lps.context', {'reference': anchor},
                           factory, 200 + 60, initialization_extra_bytes=650 - 200)
        assert during[0]['gpu_live_bytes'] == 770
        assert during[0]['gpu_workspace_bytes'] == 710
        assert store.budget_info()['gpu_workspace_bytes'] == 260
        with store.reserve_producer(FrameKey('output', 0, 'test'), FrameSpec.from_array(image)):
            with store.acquire_device(anchor):
                assert store.budget_info()['gpu_live_bytes'] == 380
        context.close()
        assert store.budget_info()['gpu_workspace_bytes'] == 0


def test_original_lifetime_peak_would_reject_the_apply_phase(tmp_path):
    with make_store(tmp_path, gpu_budget_bytes=780) as store:
        image = np.zeros(15, np.float32)
        anchor = store.publish_host(FrameKey('reference', 0, 'test'), image)
        context = _Context(SimpleNamespace(store=store), 'old', {'reference': anchor},
                           lambda _: SimpleNamespace(close=lambda: None), 650 + 60)
        try:
            with store.reserve_producer(FrameKey('output', 0, 'test'), FrameSpec.from_array(image)):
                with pytest.raises(CapacityError):
                    with store.acquire_device(anchor):
                        pytest.fail('old lifetime reservation cannot fit input and output')
        finally:
            context.close()


def test_factory_failure_refunds_both_context_reservations(tmp_path):
    with make_store(tmp_path, gpu_budget_bytes=780) as store:
        image = np.zeros(15, np.float32)
        anchor = store.publish_host(FrameKey('reference', 0, 'test'), image)
        primary = RuntimeError('construction failed')

        def factory(_):
            assert store.budget_info()['gpu_workspace_bytes'] == 710
            raise primary

        with pytest.raises(RuntimeError) as caught:
            _Context(SimpleNamespace(store=store), 'lps.context', {'reference': anchor},
                     factory, 260, initialization_extra_bytes=450)
        assert caught.value is primary
        assert store.budget_info()['gpu_workspace_bytes'] == 0
        assert store.budget_info()['gpu_pending_workspace_bytes'] == 0
