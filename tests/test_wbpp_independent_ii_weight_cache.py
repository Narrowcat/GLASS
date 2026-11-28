"""CPU-only regressions for job-local ImageIntegration measurement reuse."""
import json
import os
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from glass.wbpp_independent_integration import normalize_integrate


@pytest.fixture
def workflow(tmp_path, monkeypatch):
    from glass import wbpp_independent as pipeline
    from glass.engine import wbpp_final_integration as integration
    from glass.engine import wbpp_frame_selection as selection
    from glass.engine import wbpp_ln_estimator as ln
    from glass.engine import wbpp_measurement_gpu as measurement

    ids = ["A", "B", "C"]
    paths = {}
    for index, source_id in enumerate(ids):
        path = tmp_path / (source_id + ".npy")
        np.save(path, np.full((8, 8), .1 * (index + 1), np.float32))
        paths[source_id] = str(path)
    measured = {source_id: {"ic": None} for source_id in ids}
    calls, integrations = [], []
    rows = {source_id: {
        "PSFSignalWeight": 1. + index, "PSFSNR": 11. + index,
        "SNREstimate": 21. + index, "PSFScaleSNR": 31. + index,
    } for index, source_id in enumerate(ids)}

    def measure(image, source_id, *, weighting, inherited_metadata, relative_scale, input_is_xisf):
        assert input_is_xisf is True
        calls.append((source_id, weighting, relative_scale))
        metrics = dict(rows[source_id])
        return {"frame_id": source_id, "context": "ImageIntegration_registered", "metrics": metrics,
                "weight": {"algorithm": weighting, "value": metrics[weighting], "normalized": False},
                "audit": {"producer": "glass", "native_measurements_imported": False}}

    def integrate(images, models, weights, **kwargs):
        integrations.append({"weights": weights, **kwargs})
        return SimpleNamespace(pixels=np.full((8, 8), .25, np.float32), outputs={},
                               audit={"active_frame_ids": ids})

    monkeypatch.setattr(measurement, "measure_integration_frame_gpu", measure)
    monkeypatch.setattr(measurement, "normalize_xisf_input_gpu", lambda image: image)
    monkeypatch.setattr(selection, "select_ln_reference", lambda *args, **kwargs: {"reference_source_ids": ids})
    monkeypatch.setattr(ln, "config_from_wbpp", lambda *args, **kwargs: kwargs)
    monkeypatch.setattr(ln, "prepare_ln_reference_gpu", lambda *args, **kwargs: object())
    monkeypatch.setattr(ln, "estimate_ln_model_gpu", lambda *args, **kwargs: SimpleNamespace(
        valid=True, model=SimpleNamespace(relative_scale_factors=np.array([1.25])), audit={}))
    monkeypatch.setattr(pipeline, "_save_model", lambda *args, **kwargs: {})
    monkeypatch.setattr(integration, "integrate_gpu", integrate)

    def run(method=1, after_reference=None, name="job"):
        output = tmp_path / name
        output.mkdir()

        def progress(stage, status, *detail):
            if stage == "ln_reference" and status == "succeeded" and after_reference:
                after_reference()

        result = normalize_integrate(ids, paths, measured, {"rows": []},
            {"subframesWeightsMethod": method, "minWeight": 0}, {"options": {"tile_rows": 8}},
            output, progress, {}, [])
        return output, result

    return SimpleNamespace(ids=ids, paths=paths, measured=measured, calls=calls,
                           integrations=integrations, rows=rows, run=run)


@pytest.mark.parametrize("method,mode", [(0, "PSFSignalWeight"), (1, "PSFSNR"), (3, "SNREstimate")])
def test_reference_and_final_reuse_one_measurement_with_correct_mode_documents(workflow, method, mode):
    output, result = workflow.run(method)
    assert workflow.calls == [(source_id, "PSFSignalWeight", None) for source_id in workflow.ids]
    assert workflow.integrations[0]["reference_mode"] is True
    assert workflow.integrations[0]["weights"] == [1., 2., 3.]
    assert workflow.integrations[1]["reference_mode"] is False
    assert workflow.integrations[1]["weight_mode"] == mode
    assert workflow.integrations[1]["weights"] == [workflow.rows[source_id][mode] for source_id in workflow.ids]
    assert result["included_source_ids"] == workflow.ids
    for source_id in workflow.ids:
        for requested in {"PSFSignalWeight", mode}:
            row = json.loads((output / "integration_measurements" / (source_id + "_" + requested + ".json")).read_text())
            assert row["weight"] == {"algorithm": requested,
                                     "value": workflow.rows[source_id][requested], "normalized": False}
            assert row["metrics"] == workflow.rows[source_id]


@pytest.mark.parametrize("invalid", [None, 0., -1., 1e-30, float("nan"), float("inf")])
def test_cached_other_mode_still_requires_a_significant_weight(workflow, invalid):
    from glass.engine.wbpp_final_integration import IntegrationDataError

    workflow.rows["A"]["PSFSNR"] = invalid
    with pytest.raises(IntegrationDataError, match="Zero or insignificant ImageIntegration PSFSNR weight"):
        workflow.run()
    assert len(workflow.calls) == 3
    assert len(workflow.integrations) == 1  # The invalid final weight never reaches integration.


def test_relative_scale_keeps_measurement_cache_separate(workflow):
    workflow.run(method=2)
    assert workflow.calls == ([(source_id, "PSFSignalWeight", None) for source_id in workflow.ids]
                              + [(source_id, "PSFScaleSNR", 1.25) for source_id in workflow.ids])
    assert workflow.integrations[-1]["weights"] == [31., 32., 33.]


def test_file_revision_invalidates_cached_measurement(workflow):
    def replace_pixels():
        path = workflow.paths["A"]
        previous = os.stat(path)
        np.save(path, np.full((8, 8), .4, np.float32))
        os.utime(path, ns=(previous.st_atime_ns, previous.st_mtime_ns + 1_000_000_000))

    workflow.run(after_reference=replace_pixels)
    assert Counter(source_id for source_id, _, _ in workflow.calls) == {"A": 2, "B": 1, "C": 1}
    assert workflow.calls[-1] == ("A", "PSFSNR", None)


def test_inherited_metadata_mutation_invalidates_cached_measurement(workflow):
    workflow.measured["A"] = {"ic": {"noise": 1.}, "audit": {"producer": "glass"}}

    def update_ic():
        workflow.measured["A"]["ic"]["noise"] = 2.

    workflow.run(after_reference=update_ic)
    assert Counter(source_id for source_id, _, _ in workflow.calls) == {"A": 2, "B": 1, "C": 1}


def test_cache_does_not_cross_job_boundary(workflow):
    workflow.run(name="first")
    workflow.run(name="second")
    assert Counter(source_id for source_id, _, _ in workflow.calls) == {"A": 2, "B": 2, "C": 2}


def test_same_mode_hit_preserves_original_measurement_artifact(workflow, tmp_path):
    signatures = {}

    def remember_reference_files():
        for source_id in workflow.ids:
            path = tmp_path / "job" / "integration_measurements" / (source_id + "_PSFSignalWeight.json")
            signatures[source_id] = (path.stat().st_mtime_ns, path.read_bytes())

    output, _ = workflow.run(method=0, after_reference=remember_reference_files)
    for source_id in workflow.ids:
        path = output / "integration_measurements" / (source_id + "_PSFSignalWeight.json")
        assert (path.stat().st_mtime_ns, path.read_bytes()) == signatures[source_id]
