from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
import uuid

import pytest

from glass.api import GlassAPIError, _JobCancelled, _atomic_json
from glass.wbpp_independent import PROFILE, cancel_job
from glass.wbpp_interactive import await_decision, submit_decision


def _job(root):
    result = {"api_version": "1", "job_id": str(uuid.uuid4()), "status": "running", "profile": PROFILE,
              "output_dir": str(root), "stages": []}
    _atomic_json(root / "job.json", result)
    return result


def test_interactive_reply_is_job_bound_and_only_accepts_advertised_frame_ids(tmp_path):
    job = _job(tmp_path)
    requested = Event()
    events = []

    def progress(key, status, detail):
        events.append((key, status, detail))
        if status == "running":
            requested.set()

    with ThreadPoolExecutor(1) as pool:
        operation = pool.submit(await_decision, tmp_path, "frame_selection", ["F1", "F2"], [], progress)
        try:
            assert requested.wait(5)
            detail = events[0][2]
            reply = {"token": detail["token"], "job_id": job["job_id"], "selected_source_ids": ["F2"]}
            with pytest.raises(GlassAPIError, match="not running"):
                submit_decision(tmp_path, {**reply, "job_id": str(uuid.uuid4())})
            with pytest.raises(GlassAPIError, match="from the advertised candidates"):
                submit_decision(tmp_path, {**reply, "selected_source_ids": ["F3"]})
            with pytest.raises(GlassAPIError, match="Invalid decision token"):
                submit_decision(tmp_path, {**reply, "token": "../outside"})
            assert submit_decision(tmp_path, reply) == submit_decision(tmp_path, reply)
            assert operation.result(5) == ["F2"]
            with pytest.raises(GlassAPIError, match="earlier selection"):
                submit_decision(tmp_path, {**reply, "selected_source_ids": ["F1"]})
        finally:
            if not operation.done():
                cancel_job(tmp_path, job["job_id"])


def test_interactive_wait_responds_to_the_regular_cancel_marker(tmp_path):
    job = _job(tmp_path)
    requested = Event()

    def progress(key, status, detail):
        if status == "running":
            requested.set()
            assert Path(detail["request_path"]).parent == tmp_path / "decisions"

    with ThreadPoolExecutor(1) as pool:
        operation = pool.submit(await_decision, tmp_path, "frame_selection", ["F1"], [], progress)
        try:
            assert requested.wait(5)
            reply = cancel_job(tmp_path, job["job_id"])
            assert reply["cancellation_requested"]
            with pytest.raises(_JobCancelled, match="waiting for a panel decision"):
                operation.result(5)
        finally:
            if not operation.done():
                cancel_job(tmp_path, job["job_id"])
