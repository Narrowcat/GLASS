from pathlib import PureWindowsPath
from types import SimpleNamespace

import pytest

from glass.api import GlassAPIError
from glass import wbpp_independent_store as store


def test_local_fixed_volumes_do_not_depend_on_drive_letter(monkeypatch):
    seen = []

    def drive_type(root):
        seen.append(root)
        return 3

    monkeypatch.setattr(store.ctypes, "WinDLL", lambda *a, **k: SimpleNamespace(GetDriveTypeW=drive_type))
    store._require_local_output_volume(PureWindowsPath("C:/jobs/new"))
    store._require_local_output_volume(PureWindowsPath("P:/GPUWBPP-tests/new"))
    assert seen == ["C:\\", "P:\\"]


def test_remote_locations_are_rejected_before_cuda_setup(monkeypatch):
    monkeypatch.setattr(store.ctypes, "WinDLL", lambda *a, **k: SimpleNamespace(GetDriveTypeW=lambda root: 4))
    for path in (PureWindowsPath("Z:/mapped-share/job"), PureWindowsPath("//server/share/job")):
        with pytest.raises(GlassAPIError) as failure:
            store._require_local_output_volume(path)
        assert failure.value.code == "unsupported_cache_location"
    with pytest.raises(GlassAPIError) as failure:
        store._new_runtime("//server/share/job", {})
    assert failure.value.code == "unsupported_cache_location"
