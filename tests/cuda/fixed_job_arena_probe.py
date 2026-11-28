"""Small GPU lifetime/capacity probe, executed only by the GPU queue owner."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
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
    parser.add_argument('--expected-sha256', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--dll-dir', type=Path, required=True)
    parser.add_argument('--physical-query', type=Path, required=True)
    args = parser.parse_args()
    assert hashlib.sha256(args.native.read_bytes()).hexdigest() == args.expected_sha256
    dll_directory = os.add_dll_directory(str(args.dll_dir.resolve())) if os.name == 'nt' else None
    spec = importlib.util.spec_from_file_location('_glass_wbpp_native', args.native)
    native = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = native
    spec.loader.exec_module(native)
    physical_spec = importlib.util.spec_from_file_location('frozen_physical_query', args.physical_query)
    physical_module = importlib.util.module_from_spec(physical_spec)
    physical_spec.loader.exec_module(physical_module)
    physical = physical_module.NvmlCapacity(native.device_memory_info()['pci_bus_id'])
    before_physical = physical.snapshot()
    capacity = 32 * 1024**2
    assert before_physical['free_bytes'] >= capacity + 256 * 1024**2
    context = native.create_job_transfer_context(reserved_gpu_bytes=capacity, pinned_slot_bytes=1024**2)
    evidence = []
    try:
        info = context.info()
        assert info['gpu_arena']['budget_bytes'] == capacity
        assert 0 < info['gpu_arena']['reserved_bytes'] <= capacity
        assert info['gpu_arena']['active_bytes'] == 0
        assert info['gpu_arena']['driver_allocations'] == 1
        evidence.append(dict(case='reservation', info=info, physical_before=before_physical,
                             physical_after=physical.snapshot()))
        bits = np.array([0, 0x80000000, 1, 0x007fffff, 0x7f800000, 0xff800000,
                         0x7fc00123, 0xffc00123, 0x3f800000], np.uint32)
        pixels = np.tile(bits, 4096).reshape(256, 144).view(np.float32)
        source = context.upload(pixels)
        before = context.info()
        try:
            context.allocate((capacity + 1,), np.uint8)
            raise AssertionError('arena exceeded its fixed capacity')
        except MemoryError:
            pass
        after = context.info()
        for key in ('allocations', 'live_tensors', 'live_device_bytes'):
            assert after[key] == before[key], key
        assert after['gpu_arena'] == before['gpu_arena']
        evidence.append(dict(case='allocation_rejected_without_growth', info=after))

        def clone_and_compare(_):
            tensor = context.clone(source)
            result = context.download(tensor)
            assert np.array_equal(result.view(np.uint32), pixels.view(np.uint32))
            return tensor

        with ThreadPoolExecutor(max_workers=4) as workers:
            clones = list(workers.map(clone_and_compare, range(16)))
        assert context.info()['gpu_arena']['driver_allocations'] == 1
        clones.clear()
        gc.collect()
        assert np.array_equal(context.download(source).view(np.uint32), pixels.view(np.uint32))
        evidence.append(dict(case='cross_thread_copy_and_retirement', info=context.info()))
        # Escaped published tensors keep the arena alive after transfer streams
        # close. Re-closing after the final owner dies must then return the pool.
        context.close()
        held = context.info()
        assert held['closed'] and held['live_tensors'] == 1
        assert held['gpu_arena']['reserved_bytes'] <= capacity
        assert held['gpu_arena']['active_bytes'] > 0
        source.synchronize()
        evidence.append(dict(case='escaped_tensor_still_charged', info=held))
        del source
        gc.collect()
        context.close()
        final = context.info()
        assert final['closed']
        for key in ('live_tensors', 'live_device_bytes', 'live_events', 'leaked_device_bytes', 'pinned_bytes'):
            assert final[key] == 0, key
        assert final['allocations'] == final['frees']
        arena = final['gpu_arena']
        assert arena['active_bytes'] == arena['reserved_bytes'] == 0
        assert arena['driver_allocations'] == arena['driver_frees'] == 1
        assert not arena['poisoned']
        evidence.append(dict(case='zero_closure', info=final, physical_after=physical.snapshot()))
        report = dict(status='passed', checks=5, cases=evidence, native_sha256=args.expected_sha256)
        args.out.write_text(json.dumps(report, indent=2)+'\n', encoding='utf8')
        print(json.dumps(dict(status='passed', checks=5, out=str(args.out))))
    finally:
        context.close()
        physical.close()
        if dll_directory is not None:
            dll_directory.close()


if __name__ == '__main__':
    main()
