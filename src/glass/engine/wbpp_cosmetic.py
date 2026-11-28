"""Independent ImageCalibration cosmetic maps and ordered GPU replacement.

The map is derived from the prepared master dark, not from the target light.
Apply it after master calibration and before output pedestal and truncation.
Native PixInsight is a development oracle only and is never imported/launched.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import inspect
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray


class UnsupportedCosmetic(ValueError):
    code = "unsupported_cosmetic"


@dataclass(frozen=True)
class CosmeticMap:
    """0 = unchanged, 1 = low defect, 2 = high defect (high takes precedence)."""

    mask: NDArray[np.uint8]
    audit: dict[str, Any]


@dataclass(frozen=True)
class CosmeticResult:
    pixels: NDArray[np.float32]
    audit: dict[str, Any]


@dataclass(frozen=True)
class CosmeticDeviceResult:
    """Published immutable DeviceTensor plus small audit metadata; no array coercion."""

    pixels: Any
    audit: dict[str, Any]


def estimate_cosmetic_device(shape: tuple[int, int]) -> dict[str, int]:
    """Pure upper-bound admission estimate, excluding the already resident input.

    CUB's exact scratch requirement is queried at context creation and must fit
    the conservative bound. All real allocations join the input's job account.
    No backend import, device probe, allocation or sample read occurs here.
    """
    if not isinstance(shape, (tuple, list)) or len(shape) != 2:
        raise UnsupportedCosmetic("cosmetic device shape must be (height,width)")
    height, width = (_integer(value, "dimension", 7, 2**31-1) for value in shape)
    pixels = height * width
    if pixels > 2**31-1:
        raise UnsupportedCosmetic("cosmetic device pixel count exceeds INT_MAX")
    arena = 16*pixels + 1024*1024
    map_workspace = 8*pixels + 48*height + 80
    return {
        "pixels": pixels,
        "algorithm_scratch_bound_bytes": arena,
        "map_workspace_bytes": map_workspace,
        "prepare_peak_extra_bytes": max(pixels+map_workspace+arena, 17*pixels+arena+8),
        "persistent_max_bytes": 9*pixels+8,
        "apply_extra_bytes": 4*pixels,
    }


class CosmeticDeviceContext:
    """One prepared-dark map and ordered sparse list reused for a job's frames.

    The input is an existing published HW float32 DeviceTensor. No complete
    image or mask is uploaded/downloaded by this context. Its source dark can
    be evicted after preparation; persistent map/indices and private scratch
    allocations are charged to that tensor's job accounting domain. Apply after
    calibration, before pedestal/truncation. Call ``close`` to release ownership;
    outputs and an explicitly requested diagnostic mask remain valid afterward.
    """

    def __init__(self, prepared_dark: Any, *, low: bool = False, high: bool = True,
                 low_sigma: int = 5, high_sigma: int = 10):
        if type(low) is not bool or type(high) is not bool:
            raise UnsupportedCosmetic("low and high must be booleans")
        low_sigma = _integer(low_sigma, "low_sigma", 1, 100)
        high_sigma = _integer(high_sigma, "high_sigma", 1, 100)
        from glass.engine.wbpp_gpu import CUDAUnavailableError

        native = _backend("cuda")
        if not getattr(native, "cuda_cosmetic_device", False):
            raise CUDAUnavailableError("WBPP CUDA module requires cosmetic DeviceTensor support")
        if not isinstance(prepared_dark, native.DeviceTensor):
            raise UnsupportedCosmetic("prepared_dark must be a DeviceTensor; upload through the job store")
        estimate_cosmetic_device(prepared_dark.shape)
        if prepared_dark.dtype != np.dtype(np.float32):
            raise UnsupportedCosmetic("prepared_dark DeviceTensor must contain float32 samples")
        self._native = native
        self._context = native.CosmeticDeviceContext(prepared_dark, low, high, low_sigma, high_sigma)

    def info(self) -> dict[str, Any]:
        return dict(self._context.info())

    def mask_tensor(self) -> Any:
        """Return the immutable diagnostic mask handle; explicitly download elsewhere."""
        return self._context.mask_tensor()

    def apply_device(self, calibrated_image: Any, *, kernel_radius: int = 1,
                     sampling_step: int = 1) -> CosmeticDeviceResult:
        radius = _integer(kernel_radius, "kernel_radius", 1, 10)
        step = _integer(sampling_step, "sampling_step", 1, 3)
        if not isinstance(calibrated_image, self._native.DeviceTensor):
            raise UnsupportedCosmetic("calibrated_image must be a DeviceTensor")
        result = self._context.apply_device(calibrated_image, radius, step)
        audit = dict(result["audit"], operation="imagecalibration_cosmetic_apply",
                     backend="cuda", cpu_fallback=False, native_runtime_required=False,
                     kernel_radius=radius, sampling_step=step,
                     replacement="row_order_inplace_clipped_square_excluding_center_median",
                     placement="after_master_calibration_before_output_pedestal_and_truncation",
                     gpu_execution="persistent_ordered_sparse_defect_kernel",
                     cosmetic_map_source="prepared_master_dark")
        return CosmeticDeviceResult(result["pixels"], audit)

    def close(self) -> None:
        self._context.close()

    def __enter__(self) -> CosmeticDeviceContext:
        if self.info()["closed"]:
            raise RuntimeError("cosmetic device context is closed")
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


def _image(image: ArrayLike) -> NDArray[np.float32]:
    value = np.asarray(image)
    if value.ndim != 2 or not value.size or np.iscomplexobj(value):
        raise UnsupportedCosmetic("cosmetic correction requires a nonempty real 2-D image")
    if value.dtype.kind not in "fiu":
        raise UnsupportedCosmetic("cosmetic samples must be numeric normalized intensities")
    with np.errstate(over="ignore", invalid="ignore"):
        value = np.ascontiguousarray(value, dtype=np.float32)
    if not np.all(np.isfinite(value)):
        raise UnsupportedCosmetic("cosmetic samples must remain finite in float32")
    return value


def _integer(value: int, name: str, low: int, high: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise UnsupportedCosmetic(f"{name} must be an integer in [{low},{high}]")
    if not low <= value <= high:
        raise UnsupportedCosmetic(f"{name} must be an integer in [{low},{high}]")
    return int(value)


def _backend(backend: str):
    if backend not in {"cuda", "cpu_reference"}:
        raise UnsupportedCosmetic("backend must be cuda or cpu_reference")
    if backend == "cpu_reference":
        return None
    from glass.engine.wbpp_gpu import CUDAUnavailableError, _backend as cuda_backend

    native = cuda_backend()
    if not getattr(native, "cuda_cosmetic", False):
        raise CUDAUnavailableError("installed WBPP CUDA module lacks cosmetic correction")
    return native


def _reference_map(image, low, high, low_sigma, high_sigma):
    from glass.engine.wbpp_local_normalization import _fma_function

    fma = _fma_function()
    padded = np.pad(image, 3, mode="symmetric")
    h, w = image.shape
    values = np.stack([
        padded[3+dy:3+dy+h, 3+dx:3+dx+w]
        for dy in range(-3, 4) for dx in range(-3, 4) if dx*dx+dy*dy <= 12
    ])
    residual = image-np.median(values, axis=0)
    ordered = np.sort(residual, axis=None).astype(np.float64)
    center = float(np.median(ordered))
    split = int(np.searchsorted(ordered, center, side="right"))
    ml = float(center-np.median(ordered[:split])) if split else 0.0
    mh = float(np.median(ordered[split:])-center) if split < ordered.size else 0.0
    totals, errors = np.zeros(6), np.zeros(6)
    usable = ml > 0 and mh > 0
    rl, rh = ((1/(9*ml), 1/(9*mh)) if usable else (0, 0))
    for row in residual:
        lanes = np.zeros((6, 16))
        for x, v in enumerate(row):
            d = float(v)-center
            side = int(d > 0)
            lanes[4+side, x % 16] += 1
            z = d*(rh if side else rl)
            if usable and abs(z) < 1:
                q = fma(-z, z, 1.0)
                q2 = q*q
                term = d*q2
                lanes[2*side, x % 16] += term*term
                lanes[2*side+1, x % 16] += q*fma(5.0, q, -4.0)
        for stride in (1, 2, 4, 8):
            for i in range(0, 16, 2*stride):
                lanes[:, i] += lanes[:, i+stride]
        v = lanes[:, 0]-errors
        new = totals+v
        errors = (new-totals)-v
        totals = new
    totals -= errors
    scales = []
    for side in (0, 1):
        den = totals[2*side+1]**2
        scales.append(math.sqrt(totals[4+side]*totals[2*side]/den)
                      if totals[4+side] >= 2 and 1+den != 1 else 0.0)
    tl = float(np.float32(fma(-low_sigma, scales[0], center)))
    th = float(np.float32(fma(high_sigma, scales[1], center)))
    mask = np.zeros(image.shape, np.uint8)
    if low:
        mask[residual <= tl] = 1
    if high:
        mask[residual >= th] = 2
    return {"mask": mask, "center": center, "mad_low": ml, "mad_high": mh,
            "sigma_low": scales[0], "sigma_high": scales[1],
            "threshold_low": tl, "threshold_high": th}


def build_cosmetic_map(
    master_dark: ArrayLike, *, low: bool = False, high: bool = True,
    low_sigma: int = 5, high_sigma: int = 10, backend: str = "cuda",
) -> CosmeticMap:
    """Build IC's circular-7 high-pass/two-sided biweight defect map on CUDA.

    ``master_dark`` must already have its input pedestal, requested bias and
    overscan removed in the same way as the master used for image calibration.
    The map is built before dark optimization scaling. CFA changes the
    replacement sampling step, not this dark-derived map calculation.
    """
    image = _image(master_dark)
    if min(image.shape) < 7:
        raise UnsupportedCosmetic("cosmetic map requires both dimensions >= 7")
    if type(low) is not bool or type(high) is not bool:
        raise UnsupportedCosmetic("low and high must be booleans")
    low_sigma = _integer(low_sigma, "low_sigma", 1, 100)
    high_sigma = _integer(high_sigma, "high_sigma", 1, 100)
    native = _backend(backend)
    result = (native.cosmetic_map(image, low, high, low_sigma, high_sigma) if native else
              _reference_map(image, low, high, low_sigma, high_sigma))
    mask = np.asarray(result.pop("mask"), dtype=np.uint8)
    return CosmeticMap(mask, {
        "operation": "imagecalibration_cosmetic_map", "backend": backend,
        "native_runtime_required": False, "sample_units": "normalized",
        "low_enabled": low, "high_enabled": high,
        "low_sigma_parameter": low_sigma, "high_sigma_parameter": high_sigma,
        "low_count": int(np.count_nonzero(mask == 1)),
        "high_count": int(np.count_nonzero(mask == 2)),
        "filter": "circular_diameter7_median_half_sample_symmetric",
        "statistics": "median_two_sided_mad_biweight_k9_float32_thresholds",
        **result,
    })


def apply_cosmetic_map(
    calibrated_image: ArrayLike, defect_map: CosmeticMap, *, kernel_radius: int = 1,
    backend: str = "cuda", sampling_step: int = 1,
) -> CosmeticResult:
    """Replace marked pixels in row order before output pedestal/truncation.

    IC uses the already modified neighborhood when two defects are adjacent.
    The CUDA implementation preserves this dependency with an ordered sparse
    defect kernel; it does not silently change the method to a parallel stencil.
    Borders have smaller clipped neighborhoods, without mirroring or padding.
    """
    image = _image(calibrated_image)
    radius = _integer(kernel_radius, "kernel_radius", 1, 10)
    step = _integer(sampling_step, "sampling_step", 1, 3)
    if not isinstance(defect_map, CosmeticMap):
        raise UnsupportedCosmetic("defect_map must be a CosmeticMap")
    mask = np.asarray(defect_map.mask)
    if mask.shape != image.shape or mask.dtype != np.uint8 or np.any(mask > 2):
        raise UnsupportedCosmetic("cosmetic mask requires matching shape and uint8 codes 0,1,2")
    if image.size < 2:
        raise UnsupportedCosmetic("cosmetic correction requires a neighboring pixel")
    native = _backend(backend)
    if native:
        output = native.cosmetic_apply(image, np.ascontiguousarray(mask), radius, step)
    else:
        output = image.copy()
        for index in np.flatnonzero(mask):
            y, x = np.unravel_index(index, image.shape)
            patch = [float(output[yy, xx])
                     for yy in range(y-radius*step, y+radius*step+1, step)
                     for xx in range(x-radius*step, x+radius*step+1, step)
                     if 0 <= yy < image.shape[0] and 0 <= xx < image.shape[1]
                     and (yy != y or xx != x)]
            if patch:
                output[y, x] = np.float32(np.median(patch))
    return CosmeticResult(np.asarray(output, dtype=np.float32), {
        "operation": "imagecalibration_cosmetic_apply", "backend": backend,
        "native_runtime_required": False, "kernel_radius": radius, "sampling_step": step,
        "low_count": int(np.count_nonzero(mask == 1)),
        "high_count": int(np.count_nonzero(mask == 2)),
        "replacement": "row_order_inplace_clipped_square_excluding_center_median",
        "placement": "after_master_calibration_before_output_pedestal_and_truncation",
        "gpu_execution": "ordered_sparse_defect_kernel" if native else None,
    })


def calibrate_light(
    raw: ArrayLike, *, cosmetic_low: bool = False, cosmetic_high: bool = True,
    cosmetic_low_sigma: int = 5, cosmetic_high_sigma: int = 10,
    cosmetic_kernel_radius: int = 1, **calibration_options,
):
    """CUDA calibration plus IC cosmetic correction at its exact insertion point.

    Remaining keyword options have precisely the names/defaults accepted by
    :func:`glass.engine.wbpp_gpu.calibrate_light`. A master dark is required for
    enabled correction, since target-based detection is a different algorithm.
    """
    from glass.engine.wbpp_calibration import CalibrationResult
    from glass.engine.wbpp_gpu import CUDAUnavailableError, calibrate_light as base_calibrate

    bound = inspect.signature(base_calibrate).bind(raw, **calibration_options)
    bound.apply_defaults()
    p = bound.arguments
    for name in ("calibrate_dark", "optimize_darks", "overscan", "cfa"):
        if type(p[name]) is not bool:
            raise UnsupportedCosmetic(f"{name} must be boolean")
    if type(cosmetic_low) is not bool or type(cosmetic_high) is not bool:
        raise UnsupportedCosmetic("cosmetic_low and cosmetic_high must be boolean")
    ls = _integer(cosmetic_low_sigma, "cosmetic_low_sigma", 1, 100)
    hs = _integer(cosmetic_high_sigma, "cosmetic_high_sigma", 1, 100)
    radius = _integer(cosmetic_kernel_radius, "cosmetic_kernel_radius", 1, 10)
    if not cosmetic_low and not cosmetic_high:
        return base_calibrate(raw, **calibration_options)
    if p["optimize_darks"] or p["overscan"] or p["cfa"]:
        raise UnsupportedCosmetic(
            "use wbpp_calibration_extensions.calibrate_light for dark optimization, overscan or CFA")
    if p["master_dark"] is None:
        raise UnsupportedCosmetic("enabled IC cosmetic correction requires a master dark")
    target = _image(raw)
    if min(target.shape) < 7:
        raise UnsupportedCosmetic("cosmetic calibration requires both dimensions >= 7")
    masters = []
    for name in ("master_bias", "master_dark", "master_flat"):
        value = None if p[name] is None else _image(p[name])
        if value is not None and value.shape != target.shape:
            raise UnsupportedCosmetic(f"{name} dimensions differ from target")
        masters.append(value)
    scalars = []
    for name in ("input_pedestal_dn", "bias_pedestal_dn", "dark_pedestal_dn",
                 "flat_pedestal_dn", "flat_scale_clipping_factor", "auto_pedestal_limit"):
        value = p[name]
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
            raise UnsupportedCosmetic(f"{name} must be finite")
        try:
            value = float(value)
        except (OverflowError, ValueError):
            raise UnsupportedCosmetic(f"{name} must be finite") from None
        if not math.isfinite(value):
            raise UnsupportedCosmetic(f"{name} must be finite")
        scalars.append(value)
    mode = p["output_pedestal_mode"]
    if mode not in {"literal", "auto"}:
        raise UnsupportedCosmetic("output_pedestal_mode must be literal or auto")
    literal = p["output_pedestal_dn"]
    if (isinstance(literal, (bool, np.bool_)) or not isinstance(literal, (int, float, np.number))
            or not 0 <= literal <= 65535 or literal != int(literal)):
        raise UnsupportedCosmetic("output_pedestal_dn must be an integer in [0,65535]")
    native = _backend("cuda")
    if not hasattr(native, "calibrate_cosmetic"):
        raise CUDAUnavailableError("WBPP CUDA module must be rebuilt for calibration with cosmetic correction")
    result = dict(native.calibrate_cosmetic(
        target, *masters, p["calibrate_dark"], *scalars[:5], mode == "auto", int(literal),
        scalars[5], cosmetic_low, cosmetic_high, ls, hs, radius,
    ))
    pixels = result.pop("pixels")
    result.update(
        actual_backend="cuda", cpu_fallback=False, native_runtime_required=False,
        intensity_units="normalized_0_1", cosmetic_kernel_radius=radius,
        cosmetic_low=cosmetic_low, cosmetic_high=cosmetic_high,
        cosmetic_low_sigma=ls, cosmetic_high_sigma=hs,
        operation_order=["input_pedestal", "master_preparation", "bias_dark_subtraction",
                         "flat_division", "cosmetic_correction", "output_pedestal", "truncate_0_1"],
        cosmetic_map_source="prepared_master_dark", cfa=False,
        bias_enabled=masters[0] is not None, dark_enabled=True, flat_enabled=masters[2] is not None,
        truncation_stage="after_cosmetic_and_output_pedestal",
    )
    result["keywords"] = {"PEDESTAL": result["output_pedestal_dn"]} if result["output_pedestal_dn"] else {}
    return CalibrationResult(np.asarray(pixels, dtype=np.float32), result)
