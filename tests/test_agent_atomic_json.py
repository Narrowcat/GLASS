import ctypes
from ctypes import wintypes
import json
import os
import threading
import time

import pytest

from glass import api


def _locked(code):
    error = PermissionError(13, "temporary sharing violation")
    error.winerror = code
    return error


@pytest.mark.parametrize("code", [5, 32, 33])
def test_transient_windows_replace_keeps_old_json_until_success(tmp_path, monkeypatch, code):
    path = tmp_path / "job.json"
    api._atomic_json(path, {"generation": 0})
    original = os.replace
    calls, pauses = [], []

    def replace(source, target):
        calls.append(source)
        assert json.loads(path.read_text()) == {"generation": 0}
        assert json.loads(source.read_text()) == {"generation": 1}
        if len(calls) < 3:
            raise _locked(code)
        original(source, target)

    monkeypatch.setattr(api.os, "replace", replace)
    monkeypatch.setattr(api.time, "sleep", pauses.append)
    api._atomic_json(path, {"generation": 1})
    assert json.loads(path.read_text()) == {"generation": 1}
    assert len(set(calls)) == 1
    assert pauses == [.01, .02]
    assert not list(tmp_path.glob("*.tmp"))


def test_persistent_windows_denial_remains_bounded_and_visible(tmp_path, monkeypatch):
    path = tmp_path / "job.json"
    path.write_text('{"generation": 0}')
    calls, pauses = [], []
    error = _locked(5)

    def replace(*args):
        calls.append(args)
        raise error

    monkeypatch.setattr(api.os, "replace", replace)
    monkeypatch.setattr(api.time, "sleep", pauses.append)
    with pytest.raises(PermissionError) as caught:
        api._atomic_json(path, {"generation": 1})
    assert caught.value is error
    assert len(calls) == 21 and len(pauses) == 20
    assert sum(pauses) < 2
    assert json.loads(path.read_text()) == {"generation": 0}
    assert not list(tmp_path.glob("*.tmp"))


def test_unrelated_os_error_is_not_retried(tmp_path, monkeypatch):
    error = OSError(22, "invalid argument")
    def replace(*args):
        raise error
    monkeypatch.setattr(api.os, "replace", replace)
    monkeypatch.setattr(api.time, "sleep", lambda _: pytest.fail("unrelated error was retried"))
    with pytest.raises(OSError) as caught:
        api._atomic_json(tmp_path / "job.json", {"generation": 1})
    assert caught.value is error


def test_windows_crt_permission_error_without_winerror_is_recognized():
    error = PermissionError(13, "CRT access denied")
    assert api._windows_file_busy(error) is (os.name == "nt")


@pytest.mark.parametrize("code", [5, 32, 33])
def test_json_reader_retries_transient_replacement_locks(tmp_path, monkeypatch, code):
    path = tmp_path / "job.json"
    path.write_text('{"generation": 2}')
    original = type(path).read_text
    attempts = []
    def read(self, **kwargs):
        attempts.append(self)
        if len(attempts) < 3:
            raise _locked(code)
        return original(self, **kwargs)
    monkeypatch.setattr(type(path), "read_text", read)
    monkeypatch.setattr(api.time, "sleep", lambda _: None)
    assert api._read_json(path) == {"generation": 2}
    assert len(attempts) == 3


def test_malformed_json_is_not_hidden_by_reader_retry(tmp_path, monkeypatch):
    path = tmp_path / "job.json"
    path.write_text("not json")
    monkeypatch.setattr(api.time, "sleep", lambda _: pytest.fail("malformed JSON retried"))
    with pytest.raises(json.JSONDecodeError):
        api._read_json(path)


@pytest.mark.skipif(os.name != "nt", reason="Windows file-sharing semantics")
def test_real_windows_reader_lock_is_retried_atomically(tmp_path):
    path = tmp_path / "job.json"
    api._atomic_json(path, {"generation": 0})
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
        ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    kernel.CreateFileW.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.CreateFileW(str(path), 0x80000000, 3, None, 3, 0, None)
    assert handle != ctypes.c_void_p(-1).value
    with pytest.raises(PermissionError):
        probe = tmp_path / "probe.json"
        probe.write_text("{}")
        os.replace(probe, path)
    def release():
        time.sleep(.05)
        kernel.CloseHandle(handle)
    thread = threading.Thread(target=release)
    thread.start()
    try:
        api._atomic_json(path, {"generation": 1, "payload": "x" * 10000})
    finally:
        thread.join(timeout=2)
    assert not thread.is_alive()
    assert json.loads(path.read_text())["generation"] == 1
    assert not list(tmp_path.glob("*.tmp"))
