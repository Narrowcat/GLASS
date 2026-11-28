"""CPU checks of the root-run witness, never import CUDA/native modules."""
import numpy as np
import pytest
from tools.wbpp_rcr_batch_witness import witness


class Context:
    def summarize_triplet(self, anchor, row, cap, diagnostics=False):
        n = row.shape[1]
        assert cap > 0 and diagnostics
        return dict(values=np.array([[r.sum(), 0, n, 0] for r in row], dtype=np.float64),
                    implementations=["fake"] * 3, robust=[dict(status=0)] * 3,
                    retained_mask=np.ones((3, n), dtype=np.uint8),
                    sorted_source_ids=np.tile(np.arange(n, dtype=np.int32), (3, 1)))

    def summarize_batch(self, anchor, rows, cap, diagnostics=False):
        packets = [self.summarize_triplet(anchor, r, cap, diagnostics) for r in rows]
        return dict(values=np.stack([p["values"] for p in packets]),
                    implementations=[p["implementations"] for p in packets],
                    robust=[p["robust"] for p in packets],
                    retained_mask=[p["retained_mask"] for p in packets],
                    sorted_source_ids=np.concatenate([p["sorted_source_ids"].ravel() for p in packets]),
                    workspace=dict(live_bytes_after_call=0, unclassified_default_copy_bytes=0, peak_bytes=0, h2d_bytes=sum(r.nbytes for r in rows), d2h_bytes=sum(r.size*5 for r in rows)))


def test_ragged_witness_complete_guards_and_original_inputs():
    rows = [np.arange(3*n, dtype=np.float64).reshape(3, n) for n in (152, 3232, 5980)]
    before = [r.copy() for r in rows]
    packet = witness(Context(), object(), rows, 64*1024*1024)
    assert packet["values"].shape == (12, 3, 4)
    for a, b in zip(rows, before):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("fault", ["summary", "dtype", "ids", "route", "leak", "cap", "h2d", "d2h", "unclassified"])
def test_witness_rejects_scientific_and_accounting_divergence(fault):
    class Broken(Context):
        def summarize_batch(self, *args, **kwargs):
            p = super().summarize_batch(*args, **kwargs)
            if fault == "summary": p["values"][0, 0, 0] += 1
            if fault == "dtype": p["values"] = p["values"].astype(np.float32)
            if fault == "ids": p["sorted_source_ids"][0] = -1
            if fault == "route": p["implementations"][0][0] = "wrong"
            if fault == "leak": p["workspace"]["live_bytes_after_call"] = 1
            if fault == "cap": p["workspace"]["peak_bytes"] = 100001
            if fault == "h2d": p["workspace"]["h2d_bytes"] = 0
            if fault == "d2h": p["workspace"]["d2h_bytes"] = 0
            if fault == "unclassified": p["workspace"]["unclassified_default_copy_bytes"] = 1
            return p
    with pytest.raises(AssertionError):
        witness(Broken(), object(), [np.ones((3, 64))], 100000, guards=False)
