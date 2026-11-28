"""Pure descriptor validation and optional byte-exact CUDA transport/lifetimes."""

from concurrent.futures import ThreadPoolExecutor
import gc
import importlib

import numpy as np
import pytest


@pytest.fixture
def native_cpu():
    try:
        native = importlib.import_module("_glass_wbpp_native")
    except (ImportError, OSError):
        pytest.skip("optional WBPP CUDA module unavailable")
    if not getattr(native, "cuda_device_tensor", False):
        pytest.skip("WBPP CUDA module requires device tensor rebuild")
    return native


@pytest.fixture
def gpu(native_cpu):
    if not native_cpu.cuda_available():
        pytest.skip("NVIDIA CUDA device unavailable")
    return native_cpu


@pytest.mark.parametrize("dtype,shape", [(np.float32, (7, 13)), (np.uint16, (2, 3, 17)),
                                        (np.uint8, (5,)), (np.float64, (3, 11, 2)),
                                        (np.uint32, (7, 9)), (np.uint64, (3, 19))])
def test_cpu_spec_dtype_and_checked_byte_geometry(native_cpu, dtype, shape):
    # This function performs no CUDA calls, including device discovery.
    spec = native_cpu.device_tensor_spec(shape, np.dtype(dtype))
    assert spec == {"shape": shape, "dtype": np.dtype(dtype),
                    "elements": int(np.prod(shape)), "nbytes": int(np.prod(shape)) * np.dtype(dtype).itemsize}


@pytest.mark.parametrize("shape", [(), (0, 2), (-1,), (True, 5), (1.25,), (2**62, 8)])
def test_cpu_spec_rejects_empty_noninteger_and_overflow(native_cpu, shape):
    with pytest.raises((ValueError, TypeError, OverflowError)):
        native_cpu.device_tensor_spec(shape, np.float32)


@pytest.mark.parametrize("dtype", [np.int16, np.int64, np.float16, np.complex64, np.bool_, ">f4", "O"])
def test_cpu_spec_rejects_unsupported_representation(native_cpu, dtype):
    with pytest.raises(ValueError, match="dtype"):
        native_cpu.device_tensor_spec((3, 7), dtype)


def _samples(dtype, shape=(17, 29)):
    result = np.arange(np.prod(shape), dtype=dtype).reshape(shape)
    if np.dtype(dtype) == np.dtype(np.float32):
        result.view(np.uint32).flat[:6] = [0x80000000, 0x7FC01234, 0x7F800000,
                                         0xFF800000, 0x00000001, 0xBF800000]
    elif np.dtype(dtype) == np.dtype(np.float64):
        result.view(np.uint64).flat[:6] = [0x8000000000000000, 0x7FF8000000001234,
                                         0x7FF0000000000000, 0xFFF0000000000000,
                                         0x0000000000000001, 0xBFF0000000000000]
    elif np.dtype(dtype) == np.dtype(np.uint16):
        result.flat[:3] = [0, 65535, 32768]
    elif np.dtype(dtype) == np.dtype(np.uint32):
        result.flat[:4] = [0, 2**32 - 1, 2**31, 2**24 + 1]
    elif np.dtype(dtype) == np.dtype(np.uint64):
        result.flat[:4] = [0, 2**64 - 1, 2**63, 2**53 + 1]
    return result


@pytest.mark.parametrize("dtype", [np.float32, np.uint16, np.uint8, np.float64, np.uint32, np.uint64])
def test_gpu_transport_preserves_bits_and_owns_upload_staging(gpu, dtype):
    context = gpu.create_job_transfer_context(pinned_slot_bytes=257)
    original = _samples(dtype)
    expected_bytes = original.view(np.uint8).copy()
    try:
        tensor = context.upload(original)
        original.fill(0)  # No outstanding transfer may still borrow this array.
        assert tensor.shape == original.shape
        assert tensor.dtype == np.dtype(dtype)
        assert tensor.nbytes == original.nbytes
        assert tensor.device_id == 0
        assert not hasattr(tensor, "__array__")
        assert not hasattr(tensor, "close")
        before = context.info()["d2h_bytes"]
        assert np.asarray(tensor).dtype == np.dtype(object)
        assert context.info()["d2h_bytes"] == before
        actual = context.download(tensor)
        np.testing.assert_array_equal(actual.view(np.uint8), expected_bytes)
        info = context.info()
        assert info["h2d_bytes"] == info["d2h_bytes"] == original.nbytes
        assert info["pinned_bytes"] == 4 * 257
        assert info["peak_pinned_bytes"] == 4 * 257
        assert info["allocations"] == info["live_tensors"] == 1
        assert info["live_device_bytes"] == tensor.nbytes
        assert info["asynchronous_allocations"] + info["legacy_allocations"] == 1
        tensor.synchronize()
        assert tensor.info()["active_read_leases"] == 0
        assert tensor.info()["pending_consumer_events"] == 0
        assert tensor.info()["consumers_complete"]
        assert tensor.info()["pending_release_bytes"] == 0
        del tensor
        gc.collect()
        assert context.info()["live_device_bytes"] == 0
        assert context.info()["frees"] == 1
    finally:
        context.close()
    assert context.info()["pinned_bytes"] == 0
    assert context.info()["live_events"] == 0
    assert context.info()["leaked_device_bytes"] == 0


def test_gpu_context_close_drains_transfers_without_invalidating_published_tensor(gpu):
    source = _samples(np.float32)
    first = gpu.JobTransferContext(pinned_slot_bytes=1024)
    tensor = first.upload(source)
    first.close()
    first.close()
    assert first.info()["closed"]
    assert first.info()["live_device_bytes"] == source.nbytes
    with pytest.raises(RuntimeError, match="closed"):
        first.upload(source)
    with pytest.raises(RuntimeError, match="closed"):
        first.download(tensor)
    second = gpu.JobTransferContext(pinned_slot_bytes=511)
    try:
        np.testing.assert_array_equal(second.download(tensor).view(np.uint8), source.view(np.uint8))
        del tensor
        gc.collect()
        assert first.info()["live_device_bytes"] == 0
        assert first.info()["live_events"] == 0
    finally:
        second.close()


def test_gpu_streaming_npy_hydration_and_checkpoint_need_only_byte_chunks(gpu, tmp_path):
    original = _samples(np.float64, (31, 37))
    input_path, output_path = tmp_path / "input.npy", tmp_path / "output.npy"
    np.save(input_path, original, allow_pickle=False)
    mapped = np.load(input_path, mmap_mode="r", allow_pickle=False)
    context = gpu.JobTransferContext(pinned_slot_bytes=997)
    tensor = context.allocate(mapped.shape, mapped.dtype)
    try:
        assert not tensor.info()["published"]
        with pytest.raises(RuntimeError, match="published"):
            context.download_bytes(tensor, 0, 17)
        source_bytes = mapped.reshape(-1).view(np.uint8)
        for offset in range(0, tensor.nbytes, 4093):
            chunk = source_bytes[offset:offset + 4093].copy()
            context.upload_bytes(tensor, offset, chunk)
            chunk.fill(0)
        del source_bytes
        mapped._mmap.close()
        context.publish_upload(tensor)
        checkpoint = np.lib.format.open_memmap(output_path, mode="w+", dtype=tensor.dtype, shape=tensor.shape)
        destination = checkpoint.reshape(-1).view(np.uint8)
        for offset in range(0, tensor.nbytes, 2039):
            count = min(2039, tensor.nbytes - offset)
            destination[offset:offset + count] = context.download_bytes(tensor, offset, count)
        del destination
        checkpoint.flush()
        checkpoint._mmap.close()
        np.testing.assert_array_equal(np.load(output_path).view(np.uint8), original.view(np.uint8))
        assert context.info()["h2d_bytes"] == context.info()["d2h_bytes"] == original.nbytes
        assert context.info()["peak_pinned_bytes"] == 4 * 997
        with pytest.raises(RuntimeError, match="immutable"):
            context.upload_bytes(tensor, 0, np.ones(1, np.uint8))
        with pytest.raises(RuntimeError, match="immutable"):
            context.publish_upload(tensor)
    finally:
        del tensor
        context.close()


def test_gpu_multiple_compute_consumers_cannot_release_source_early(gpu):
    original = _samples(np.uint16, (97, 131))
    contexts = [gpu.JobTransferContext(pinned_slot_bytes=4096) for _ in range(3)]
    try:
        source = contexts[0].upload(original)
        clones = [context.clone(source) for context in contexts[1:]]
        # Separate nonblocking streams have each registered their own read
        # event. synchronize must include both, and source destruction must
        # remain safe even when clone copies have not completed at return.
        source.synchronize()
        assert source.info()["pending_release_bytes"] == 0
        del source
        gc.collect()
        assert contexts[0].info()["live_device_bytes"] == 0
        for context, clone in zip(contexts[1:], clones, strict=True):
            np.testing.assert_array_equal(context.download(clone), original)
            assert context.info()["h2d_bytes"] == 0
            assert context.info()["d2d_bytes"] == original.nbytes
        clones.clear()
        del clone
        gc.collect()
        assert all(context.info()["live_device_bytes"] == 0 for context in contexts)
    finally:
        for context in contexts:
            context.close()


def test_gpu_transfer_pools_reuse_slots_across_host_worker_threads(gpu):
    context = gpu.JobTransferContext(pinned_slot_bytes=4099)
    samples = [_samples(np.float32, (23, 31)) + np.float32(i) for i in range(12)]
    try:
        def roundtrip(index):
            tensor = context.upload(samples[index])
            result = context.download(tensor)
            return index, result

        with ThreadPoolExecutor(max_workers=4) as workers:
            for index, actual in workers.map(roundtrip, range(len(samples))):
                np.testing.assert_array_equal(actual.view(np.uint8), samples[index].view(np.uint8))
        gc.collect()
        info = context.info()
        assert info["live_device_bytes"] == 0
        assert info["allocations"] == info["frees"] == len(samples)
        assert info["h2d_bytes"] == info["d2h_bytes"] == sum(sample.nbytes for sample in samples)
        assert info["pinned_bytes"] == info["peak_pinned_bytes"] == 4 * 4099
    finally:
        context.close()


def test_gpu_bytes_reject_bounds_wrong_context_and_invalid_host_representation(gpu):
    first = gpu.JobTransferContext(pinned_slot_bytes=64)
    second = gpu.JobTransferContext(pinned_slot_bytes=64)
    tensor = first.allocate((3, 5), np.float32)
    try:
        for offset, count in [(tensor.nbytes, 1), (tensor.nbytes - 1, 2), (0, 0)]:
            with pytest.raises(ValueError, match="range"):
                first.download_bytes(tensor, offset, count)
        with pytest.raises(ValueError, match="range"):
            first.upload_bytes(tensor, tensor.nbytes, np.ones(1, np.uint8))
        with pytest.raises(ValueError, match="uint8"):
            first.upload_bytes(tensor, 0, np.ones(1, np.uint16))
        with pytest.raises(ValueError, match="producer stream"):
            second.upload_bytes(tensor, 0, np.ones(1, np.uint8))
        with pytest.raises(ValueError, match="contiguous"):
            first.upload(np.zeros((4, 4), np.float32)[:, ::2])
        with pytest.raises(ValueError, match="dtype"):
            first.upload(np.zeros((3, 5), np.int16))
        with pytest.raises(ValueError, match="positive"):
            first.allocate((0,), np.float32)
    finally:
        del tensor
        first.close()
        second.close()


def test_gpu_wrong_device_tensor_is_explicit_when_two_gpus_available(gpu):
    try:
        second = gpu.JobTransferContext(device_id=1, pinned_slot_bytes=64)
    except (ValueError, RuntimeError):
        pytest.skip("second CUDA device unavailable")
    first = gpu.JobTransferContext(device_id=0, pinned_slot_bytes=64)
    tensor = first.upload(np.ones((3, 5), np.float32))
    try:
        with pytest.raises(ValueError, match="another GPU"):
            second.download(tensor)
        with pytest.raises(ValueError, match="another GPU"):
            second.clone(tensor)
    finally:
        del tensor
        first.close()
        second.close()
