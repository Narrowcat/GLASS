"""Synthetic transport/recovery probe; never substitutes for full35 science."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--native', type=Path, required=True)
    parser.add_argument('--sha256', required=True)
    parser.add_argument('--dll-dir', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    assert hashlib.sha256(args.native.read_bytes()).hexdigest() == args.sha256
    dll = os.add_dll_directory(str(args.dll_dir))
    spec = importlib.util.spec_from_file_location('_glass_wbpp_native', args.native)
    native = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = native
    spec.loader.exec_module(native)
    from glass.engine.wbpp_frame_store import FrameKey, FrameSpec, FrameStore
    from glass.engine.wbpp_job_runtime import JobRuntime, DeviceProduction
    context = native.create_job_transfer_context(reserved_gpu_bytes=64 * 1024**2,
                                                pinned_slot_bytes=1024**2)
    store = FrameStore(gpu_budget_bytes=64 * 1024**2, ram_budget_bytes=96 * 1024**2,
        write_queue_bytes=32 * 1024**2, transient_budget_bytes=1024**2, chunk_bytes=1024**2,
        backend=context, temp_root=args.out.parent / 'probe_cache')
    runtime = JobRuntime(store, output_dir=args.out.parent / 'probe_job')
    bits = np.arange(16 * 1024**2 // 4, dtype=np.uint32)
    data = bits.view(np.float32)
    handles = [store.publish_host(FrameKey(str(i), 0, 'test'), data) for i in range(3)]
    for handle in handles:
        with store.acquire_device(handle) as tensor:
            pass
    del tensor
    before = context.info()
    expected = np.tile(bits, 2).view(np.float32)
    spec = FrameSpec.from_array(expected)
    calls = 0
    snapshots = []
    def producer(images, backend):
        nonlocal calls
        calls += 1
        snapshots.append(backend.info()['gpu_arena'])
        output = backend.allocate(spec.shape, spec.dtype)
        raw = expected.view(np.uint8)
        for offset in range(0, raw.nbytes, 1024**2):
            backend.upload_bytes(output, offset, raw[offset:offset + 1024**2])
        backend.publish_upload(output)
        return DeviceProduction({'pixels': output})
    try:
        outputs, _ = runtime.produce('fresh_fragmented_output', {'input': handles[2]},
            {'pixels': (FrameKey('out', 0, 'test'), spec)}, producer,
            reclaim_output_on_pressure=True)
        with store.acquire_host(outputs['pixels']) as result:
            assert result.view(np.uint32).tobytes() == expected.view(np.uint32).tobytes()
        del result
        assert calls == 2
        assert snapshots[0]['available_bytes'] >= spec.nbytes
        assert snapshots[0]['largest_free_bytes'] < spec.nbytes
        assert snapshots[1]['largest_free_bytes'] >= spec.nbytes
        active = context.info()
        assert active['gpu_arena']['driver_allocations'] == 1
        assert active['gpu_arena']['reserved_bytes'] == 64 * 1024**2
    finally:
        runtime.close()
    closed = context.info()
    assert closed['gpu_arena']['active_bytes'] == closed['gpu_arena']['reserved_bytes'] == 0
    assert closed['gpu_arena']['driver_frees'] == 1 and closed['live_tensors'] == 0
    report = dict(status='passed', checks=5, calls=calls, before=before, snapshots=snapshots,
                  active=active, closed=closed, cache=store.stats())
    args.out.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(dict(status='passed', checks=5, calls=calls)))
    dll.close()


if __name__ == '__main__':
    main()
