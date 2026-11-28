"""Independent CUDA expansion of ImageIntegration statistical rejection masks.

Always supply whole image planes. Range-rejection masks are separate and must
not be seeded into this operation. No PixInsight runtime or CPU pixel fallback.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .wbpp_gpu import _backend


@dataclass(frozen=True)
class LargeScaleRejectionResult:
    expanded: np.ndarray
    support: np.ndarray
    audit: dict[str, Any]


def expand_rejection_gpu(
    masks: np.ndarray, *, protected_layers: int = 2, growth: int = 2
) -> LargeScaleRejectionResult:
    """Expand one side of statistical rejection, with full spatial context.

    ``masks`` is UInt8/bool H x W or frames x H x W; every nonzero sample
    denotes a statistical rejection. ``support`` is the additional multiscale
    support, while ``expanded`` is its union with the original mask. Neither
    input is modified. Native controls allow 1..6 layers and 1..20 growth.
    """
    image = np.asarray(masks)
    if image.ndim not in (2, 3) or any(size < 1 for size in image.shape):
        raise ValueError("masks require nonempty H x W or frames x H x W")
    if image.dtype not in (np.dtype(np.uint8), np.dtype(np.bool_)):
        raise ValueError("masks must have dtype uint8 or bool")
    for name, value, upper in (("protected_layers", protected_layers, 6), ("growth", growth, 20)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or not 1 <= value <= upper:
            raise ValueError(f"{name} requires an integer in 1..{upper}")
    backend = _backend()
    if not hasattr(backend, "large_scale_rejection"):
        raise RuntimeError("CUDA module lacks large-scale rejection; rebuild the native extension")
    result = backend.large_scale_rejection(
        np.ascontiguousarray(image, dtype=np.uint8), int(protected_layers), int(growth)
    )
    return LargeScaleRejectionResult(result["expanded"], result["support"], dict(result["audit"]))


def apply_large_scale_rejection_gpu(
    low: np.ndarray,
    high: np.ndarray,
    *,
    largeScaleClipLow: bool = False,
    largeScaleClipHigh: bool = False,
    largeScaleClipLowProtectedLayers: int = 2,
    largeScaleClipHighProtectedLayers: int = 2,
    largeScaleClipLowGrowth: int = 2,
    largeScaleClipHighGrowth: int = 2,
) -> dict[str, Any]:
    """Apply native-named controls independently to the two statistical sides."""
    if np.shape(low) != np.shape(high):
        raise ValueError("low and high rejection masks must have identical shapes")
    results: dict[str, Any] = {"low": low, "high": high, "audit": {}}
    for side, masks, enabled, layers, growth in (
        ("low", low, largeScaleClipLow, largeScaleClipLowProtectedLayers, largeScaleClipLowGrowth),
        ("high", high, largeScaleClipHigh, largeScaleClipHighProtectedLayers, largeScaleClipHighGrowth),
    ):
        if not isinstance(enabled, (bool, np.bool_)):
            raise ValueError(f"largeScaleClip{side.title()} must be boolean")
        if enabled:
            result = expand_rejection_gpu(masks, protected_layers=layers, growth=growth)
            results[side] = result.expanded
            results[side + "_support"] = result.support
            results["audit"][side] = result.audit
        else:
            results["audit"][side] = {"enabled": False}
    return results


def expand_rejection_flags_store_gpu(store, source, *, output_key,
    largeScaleClipLow=False, largeScaleClipHigh=False,
    largeScaleClipLowProtectedLayers=2, largeScaleClipHighProtectedLayers=2,
    largeScaleClipLowGrowth=2, largeScaleClipHighGrowth=2):
    """Publish a global-store II mask while preserving statistical/range bits.

    This entry point consumes II bit flags (low=1, high=2, range-low=4), unlike
    the one-side boolean ``expand_rejection_gpu`` interface. No full-image
    NumPy conversion or checkpoint is required.
    """
    from glass.engine.wbpp_frame_store import FrameSpec
    if source.spec.dtype != np.dtype(np.uint8) or len(source.spec.shape) != 2:
        raise ValueError("II rejection flags require a mono UInt8 frame handle")
    for enabled in (largeScaleClipLow, largeScaleClipHigh):
        if type(enabled) is not bool:
            raise ValueError("large-scale side controls must be booleans")
    for value, maximum in ((largeScaleClipLowProtectedLayers, 6), (largeScaleClipHighProtectedLayers, 6),
                           (largeScaleClipLowGrowth, 20), (largeScaleClipHighGrowth, 20)):
        if type(value) is not int or not 1 <= value <= maximum:
            raise ValueError("invalid large-scale layer/growth control")
    height, width = source.spec.shape
    layers = max(largeScaleClipLowProtectedLayers if largeScaleClipLow else 1,
                 largeScaleClipHighProtectedLayers if largeScaleClipHigh else 1)
    native = _backend()
    required = native.final_large_scale_workspace_bytes(width, height, layers)
    with store.reserve_producer(output_key, FrameSpec(source.spec.shape, np.uint8)) as producer:
        with store.workspace(required, label="II full-spatial mask expansion"):
            with store.acquire_device(source) as tensor:
                result = native.final_expand_rejection_tensor(tensor,
                    low=largeScaleClipLow, high=largeScaleClipHigh,
                    low_layers=largeScaleClipLowProtectedLayers, high_layers=largeScaleClipHighProtectedLayers,
                    low_growth=largeScaleClipLowGrowth, high_growth=largeScaleClipHighGrowth)
                handle = producer.publish(result)
            tensor = result = None
    return handle
