"""Exercise the exact shared C++ selector against fully sorted distance lists."""
from pathlib import Path
import json
import os
import shutil
import subprocess

import pytest


def test_sorted_distance_rank_matches_materialized_order_statistics(tmp_path):
    repo=Path(__file__).resolve().parents[1]
    source=repo/'tests/sn_sorted_rank_probe.cpp'
    if os.name=='nt':
        compiler=shutil.which('cl')
        if compiler is None:
            pytest.skip('Run from a configured MSVC developer environment')
        exe=tmp_path/'probe.exe'
        command=[compiler,'/nologo','/EHsc','/std:c++17','/O2','/fp:strict',
            '/I'+str(repo/'cpp/include'),str(source),'/Fe:'+str(exe),'/Fo:'+str(tmp_path/'probe.obj')]
    else:
        compiler=shutil.which('c++')
        if compiler is None:pytest.skip('C++ compiler unavailable')
        exe=tmp_path/'probe'
        command=[compiler,'-std=c++17','-O2','-ffp-contract=off','-I'+str(repo/'cpp/include'),str(source),'-o',str(exe)]
    subprocess.run(command,cwd=tmp_path,check=True,capture_output=True)
    result=json.loads(subprocess.check_output([str(exe)],text=True))
    assert result['populations']==1360
    assert result['exact_rank_checks']==84000
    assert result['mismatches']==0
