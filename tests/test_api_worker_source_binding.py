import json
from pathlib import Path
import subprocess
import sys

from glass.api import _child_environment


def test_disposable_module_worker_loads_callers_checkout_not_other_install(monkeypatch):
    monkeypatch.setenv("PYTHONPATH", str(Path.cwd() / "unrelated-package"))
    monkeypatch.setenv("GLASS_FAKE_OVERRIDE", "wrong")
    env = _child_environment()
    import glass.api as caller
    expected = Path(caller.__file__).resolve().parent.parent
    assert env["PYTHONPATH"] == str(expected)
    assert "GLASS_FAKE_OVERRIDE" not in env
    code = "import glass.api,json;print(json.dumps(glass.api.__file__))"
    child = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    assert Path(json.loads(child.stdout)).resolve() == Path(caller.__file__).resolve()
