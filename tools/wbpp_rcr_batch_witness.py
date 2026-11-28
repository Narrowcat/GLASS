"""Root-run GPU witness; importing this module never imports native CUDA.

Pass the existing context, anchor and ALL actual frame triplets to witness().
Optional guards exercise complete old small/capacity/extreme fallback routes.
"""
import numpy as np


def witness(context, anchor, triplets, workspace_limit_bytes, *, guards=True):
    rows = list(triplets)
    if guards:
        rng = np.random.default_rng(1042)
        rows += [np.empty((3, 0), dtype=np.float64)]
        rows += [rng.normal(size=(3, n)) for n in (1, 12, 63, 64, 8193)]
        rows += [rng.normal(size=(3, 128)) * magnitude for magnitude in (1e-110, 1e110)]
        rows += [np.ones((3, 128), dtype=np.float64)]
    before = [r.tobytes() for r in rows]
    batch = context.summarize_batch(anchor, rows, workspace_limit_bytes, diagnostics=True)
    assert batch["values"].dtype == np.float64
    assert batch["values"].shape == (len(rows), 3, 4)
    offset = 0
    for f, row in enumerate(rows):
        old = context.summarize_triplet(anchor, row, workspace_limit_bytes, diagnostics=True)
        assert batch["values"][f].tobytes() == old["values"].tobytes(), (f, "summary")
        assert batch["implementations"][f] == old["implementations"], (f, "route")
        assert batch["robust"][f] == old["robust"], (f, "robust")
        assert batch["retained_mask"][f].tobytes() == old["retained_mask"].tobytes(), (f, "mask")
        count = row.size
        assert batch["sorted_source_ids"][offset:offset+count].tobytes() == old["sorted_source_ids"].tobytes(), (f, "ids")
        assert row.tobytes() == before[f], (f, "input mutation")
        offset += count
    assert batch["workspace"]["live_bytes_after_call"] == 0
    assert batch["workspace"]["unclassified_default_copy_bytes"] == 0
    assert batch["workspace"]["peak_bytes"] <= workspace_limit_bytes
    assert batch["workspace"]["h2d_bytes"] >= sum(r.nbytes for r in rows)
    assert batch["workspace"]["d2h_bytes"] >= sum(r.size*5 for r in rows)
    return batch
