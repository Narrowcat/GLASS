"""Concurrent initial matching keeps serial outcomes, frame order and the shared budget."""
import random
import threading
import time
import weakref

import numpy as np
import pytest

from glass.engine import wbpp_registration_gpu as registration


class _Anchor:
    def __init__(self, published=True):
        self.published = published

    def info(self):
        return {"published": self.published}


def _backend(mode="per_thread"):
    return type("Backend", (), {"cuda_compute_stream_mode": mode, "registration_distortion_cohort": True,
                                "cuda_registration_cooperative_sort": True})()


def _fields(frames):
    r = np.random.default_rng(4242).uniform(30, 1800, (64, 2))
    # Frame i is recoverable from its catalog: source = reference + (i, 0).
    return r, [r + np.array([float(i), 0.]) for i in range(frames)]


def _call(peak, live=0, retained=0):
    return {"peak_bytes": peak, "allocations": 1, "live_bytes_after_call": live,
            "retained_bytes_after_call": retained, "h2d_bytes": 16, "d2h_bytes": 32, "d2d_bytes": 0,
            "unclassified_default_copy_bytes": 0}


class _Matcher:
    """Stub for _match_catalogs_impl; records admission order, overlap and reserved bytes."""

    def __init__(self, behaviour=None, delays=None):
        self.behaviour, self.delays = behaviour or {}, delays or {}
        self.lock = threading.Lock()
        self.started, self.finished, self.threads = [], [], set()
        self.active = self.max_active = self.reserved = self.max_reserved = 0

    def __call__(self, r, s, *, settings, source_star_bounds, workspace_anchor, workspace_limit_bytes,
                 build_distortion):
        assert build_distortion is False
        index = int(round(s[0, 0] - r[0, 0]))
        with self.lock:
            self.started.append(index)
            self.threads.add(threading.current_thread().name)
            self.active += 1
            self.reserved += workspace_limit_bytes or 0
            self.max_active = max(self.max_active, self.active)
            self.max_reserved = max(self.max_reserved, self.reserved)
        try:
            time.sleep(self.delays.get(index, 0.))
            kind = self.behaviour.get(index, "ok")
            calls = [_call(100 + index, live=64 if kind == "leak" else 0,
                           retained=8 if kind == "retained_failure" else 0)]
            audit = {"summary": {"success": kind in ("ok", "leak"), "frame": index},
                     "device_workspace": registration._workspace_summary(calls, workspace_limit_bytes or 0)}
            if kind in ("scientific", "retained_failure"):
                raise registration.RegistrationError("frame %d failed" % index, audit)
            if kind.startswith("critical"):
                raise registration.RegistrationWorkspaceError("frame %d critical" % index, kind, audit)
            return {"matrix": np.diag([1. + index, 1., 1.]), "audit": audit}
        finally:
            with self.lock:
                self.active -= 1
                self.reserved -= workspace_limit_bytes or 0
                self.finished.append(index)


def _run(monkeypatch, threads, frames, *, matcher, anchor=_Anchor(), backend=None, limit=None):
    monkeypatch.setattr(registration, "_native", lambda: backend or _backend())
    monkeypatch.setattr(registration, "_match_catalogs_impl", matcher)
    if threads is None:
        monkeypatch.delenv(registration.INITIAL_THREADS_ENV, raising=False)
    else:
        monkeypatch.setenv(registration.INITIAL_THREADS_ENV, str(threads))
    r, sources = _fields(frames)
    return registration.match_catalogs_cohort(r, sources, source_star_bounds=[None] * frames,
        settings=registration.RegistrationSettings(distortion_correction=False),
        workspace_anchor=anchor, workspace_limit_bytes=limit)


def _plan(frames=1):
    r, sources = _fields(frames)
    return registration.registration_workspace_estimate(len(r), len(sources[0]),
        registration.RegistrationSettings(distortion_correction=False), cooperative_sort=True)["workspace_bytes"]


def _same(a, b):
    assert type(a) is type(b)
    if isinstance(b, registration.RegistrationError):
        assert str(a) == str(b) and a.__traceback__ is None and b.__traceback__ is None
        _same(a.audit, b.audit)
    elif isinstance(b, dict):
        assert list(a) == list(b)
        for k in b:
            _same(a[k], b[k])
    elif isinstance(b, list):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            _same(x, y)
    elif isinstance(b, np.ndarray):
        assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
    else:
        assert a == b


def _science(cohort):
    return {k: v for k, v in cohort.items() if k != "initial_scheduler"}


@pytest.mark.parametrize("threads", [2, 4, 8])
def test_parallel_outcomes_order_and_calls_match_serial(monkeypatch, threads):
    behaviour = {2: "scientific", 5: "scientific"}
    delays = {i: .002 * ((7 * i) % 5) for i in range(10)}
    serial, serial_cohort = _run(monkeypatch, 1, 10, matcher=_Matcher(behaviour, delays))
    matcher = _Matcher(behaviour, delays)
    parallel, cohort = _run(monkeypatch, threads, 10, matcher=matcher)
    _same(parallel, serial)
    _same(_science(cohort), _science(serial_cohort))
    assert serial_cohort["initial_scheduler"]["serial_reason"] == "requested_serial"
    scheduler = cohort["initial_scheduler"]
    assert scheduler["serial_reason"] is None and scheduler["threads"] == threads
    assert 1 < matcher.max_active <= threads == scheduler["maximum_in_flight"]
    assert matcher.started == list(range(10))  # FIFO admission
    assert scheduler["reservation_bytes_after_join"] == 0
    assert all(name.startswith("glass-reg-initial") for name in matcher.threads)


def test_default_is_four_threads(monkeypatch):
    _, cohort = _run(monkeypatch, None, 6, matcher=_Matcher(delays={i: .002 for i in range(6)}))
    assert cohort["initial_scheduler"]["requested_threads"] == 4 == cohort["initial_scheduler"]["threads"]


def test_shared_budget_limits_concurrent_reservations(monkeypatch):
    plan = _plan()
    matcher = _Matcher(delays={i: .005 for i in range(8)})
    _, cohort = _run(monkeypatch, 8, 8, matcher=matcher, limit=2 * plan + 1)
    assert matcher.max_active == 2 and matcher.max_reserved <= 2 * plan + 1
    assert cohort["initial_scheduler"]["reservation_peak_bytes"] == 2 * plan
    assert matcher.started == list(range(8))


def test_critical_failure_stops_admission_joins_and_raises_lowest_frame(monkeypatch):
    behaviour = {1: "critical_first", 3: "critical_second"}
    delays = {0: .05, 1: .03, 2: .05, 3: 0.}
    matcher = _Matcher(behaviour, delays)
    with pytest.raises(registration.RegistrationWorkspaceError) as caught:
        _run(monkeypatch, 4, 12, matcher=matcher)
    assert caught.value.code == "critical_first"
    assert sorted(matcher.started) == [0, 1, 2, 3]
    assert sorted(matcher.finished) == [0, 1, 2, 3]
    assert not [t for t in threading.enumerate() if t.name.startswith("glass-reg-initial")]


@pytest.mark.parametrize("kind", ["leak", "retained_failure"])
def test_unconfirmed_retirement_is_critical(monkeypatch, kind):
    with pytest.raises(registration.RegistrationWorkspaceError) as caught:
        _run(monkeypatch, 4, 6, matcher=_Matcher({2: kind}))
    assert caught.value.code == "registration_initial_retirement_unconfirmed"
    assert caught.value.audit["summary"]["frame"] == 2


@pytest.mark.parametrize("threads,mode,anchor,frames,reason", [
    (1, "per_thread", _Anchor(), 4, "requested_serial"),
    (0, "per_thread", _Anchor(), 4, "requested_serial"),
    (4, "per_thread", _Anchor(), 1, "single_frame"),
    (4, "per_thread", None, 4, "no_workspace_anchor"),
    (4, "legacy", _Anchor(), 4, "stream_mode_not_per_thread"),
    (4, "per_thread", _Anchor(published=False), 4, "workspace_anchor_not_published"),
    (4, "per_thread", object(), 4, "workspace_anchor_publication_unavailable"),
])
def test_serial_fallbacks_run_on_the_calling_thread(monkeypatch, threads, mode, anchor, frames, reason):
    matcher = _Matcher()
    _, cohort = _run(monkeypatch, threads, frames, matcher=matcher, anchor=anchor, backend=_backend(mode))
    assert cohort["initial_scheduler"]["serial_reason"] == reason
    assert matcher.threads == {threading.current_thread().name} and matcher.max_active == 1


@pytest.mark.parametrize("text", ["", "x", "-1", "65", "2.0", " 4", "４"])
def test_invalid_thread_setting_is_rejected(monkeypatch, text):
    monkeypatch.setenv(registration.INITIAL_THREADS_ENV, text)
    with pytest.raises(ValueError, match=registration.INITIAL_THREADS_ENV):
        registration._initial_threads()


def test_parallel_scientific_failure_does_not_retain_borrowed_images(monkeypatch):
    class Borrowed:
        pass
    references = []

    def fail(r, s, **kwargs):
        images = {"first": Borrowed(), "second": Borrowed()}
        references.extend(weakref.ref(value) for value in images.values())
        raise registration.RegistrationError("scientific fit failure", {
            "summary": {"success": False, "failure_code": 2}, "device_workspace": {"calls": []}})
    results, cohort = _run(monkeypatch, 4, 4, matcher=fail)
    assert cohort["initial_scheduler"]["serial_reason"] is None
    assert all(isinstance(row, registration.RegistrationError) and row.__traceback__ is None for row in results)
    assert all(reference() is None for reference in references)


def test_randomized_schedules_match_serial(monkeypatch):
    rng = random.Random(20261012)
    plan = _plan()
    for _ in range(300):
        frames = rng.randint(2, 16)
        behaviour = {i: "scientific" for i in range(frames) if rng.random() < .2}
        delays = {i: rng.choice((0., 0., .0005, .001)) for i in range(frames)}
        limit = rng.choice((None, plan, 2 * plan, 3 * plan + 7))
        threads = rng.choice((2, 4, 8))
        serial, serial_cohort = _run(monkeypatch, 1, frames, matcher=_Matcher(behaviour, delays), limit=limit)
        matcher = _Matcher(behaviour, delays)
        parallel, cohort = _run(monkeypatch, threads, frames, matcher=matcher, limit=limit)
        _same(parallel, serial)
        _same(_science(cohort), _science(serial_cohort))
        cap = limit if limit is not None else frames * plan
        assert matcher.started == list(range(frames))
        assert matcher.max_active <= min(threads, frames) and matcher.max_reserved <= cap
        assert cohort["initial_scheduler"]["reservation_bytes_after_join"] == 0


def test_critical_stop_publication_is_atomic_with_admission(monkeypatch):
    """A stale stop read must not permit submission after stop publication."""
    from types import SimpleNamespace
    from concurrent.futures import ThreadPoolExecutor as RealPool

    coordinator = threading.get_ident()
    release_failure, published = threading.Event(), threading.Event()
    submitted_after_stop = []

    class Stop(threading.Event):
        checks = 0

        def is_set(self):
            value = super().is_set()
            if threading.get_ident() == coordinator:
                self.checks += 1
                if self.checks == 2 and not value:
                    release_failure.set()
                    # Without the admission lock, the first worker publishes
                    # its stop here before the coordinator submits frame 1.
                    # With it, this in-progress admission precedes publication.
                    published.wait(.2)
            return value

        def set(self):
            super().set()
            published.set()

    stop = Stop()

    class Pool(RealPool):
        def submit(self, fn, index):
            if threading.Event.is_set(stop):
                submitted_after_stop.append(index)
            return super().submit(fn, index)

    monkeypatch.setattr(registration, "threading", SimpleNamespace(Event=lambda: stop, Lock=threading.Lock))
    monkeypatch.setattr(registration, "ThreadPoolExecutor", Pool)

    def task(index):
        if index == 0:
            assert release_failure.wait(2)
            raise RuntimeError("critical frame")
        return {"audit": {"device_workspace": {"calls": [_call(1)]}}}

    outcomes, _ = registration._initial_fifo(task, [1, 1], 2, 2)
    assert published.is_set()
    assert outcomes[0][0] == "critical"
    assert submitted_after_stop == []
