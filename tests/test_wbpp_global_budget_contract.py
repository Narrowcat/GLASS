"""Explicit global admission options do not redefine legacy cache controls."""
import pytest

from glass.wbpp_independent_contract import IndependentContractError, request_schema, validate_request
from tests.test_wbpp_independent_contract import request


def test_global_options_keep_distinct_legacy_caps_and_auto_defaults(tmp_path):
    req = request(tmp_path)
    req['options'] = dict(device_cache_bytes=0, host_cache_bytes=0,
                          gpu_memory_budget_bytes=16*1024**3, ram_memory_budget_bytes=0,
                          write_queue_bytes=2*1024**3)
    normalized = validate_request(req)
    for name, value in req['options'].items():
        assert normalized['options'][name] == value
    assert 'gpu_memory_budget_bytes' not in validate_request(request(tmp_path))['options']
    schema = request_schema()['properties']['options']['properties']
    assert schema['write_queue_bytes']['minimum'] == 1
    assert schema['gpu_memory_budget_bytes']['default'] is None


@pytest.mark.parametrize('name', ['gpu_memory_budget_bytes', 'ram_memory_budget_bytes', 'write_queue_bytes'])
@pytest.mark.parametrize('value', [True, False, -1, 1.25, '32', 2**63])
def test_global_budget_rejects_invalid_int64_semantics(tmp_path, name, value):
    req = request(tmp_path)
    req['options'] = {name: value}
    with pytest.raises(IndependentContractError, match=name):
        validate_request(req)


def test_zero_write_queue_rejected_but_zero_ram_cache_and_auto_queue_are_valid(tmp_path):
    req = request(tmp_path)
    req['options'] = {'write_queue_bytes': 0}
    with pytest.raises(IndependentContractError, match='positive'):
        validate_request(req)
    req['options'] = dict(ram_memory_budget_bytes=0, gpu_memory_budget_bytes=0, write_queue_bytes=None)
    assert validate_request(req)['options']['write_queue_bytes'] is None


def test_scheduler_choice_is_explicit_and_legacy_requests_are_unchanged(tmp_path):
    req = request(tmp_path)
    assert 'scheduler' not in validate_request(req)['options']
    req['options'] = {'scheduler': 'global'}
    assert validate_request(req)['options']['scheduler'] == 'global'
    req['options']['scheduler'] = 'automatic-file-fallback'
    with pytest.raises(IndependentContractError, match='scheduler'):
        validate_request(req)
