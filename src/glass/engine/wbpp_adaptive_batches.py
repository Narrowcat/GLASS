"""R21 phase-local execution widths; never changes scientific parameters.

The 61.65 MP profile is a prior from registration_batches_20261112, not a
claim about another GPU's optimum. Live FrameStore/native workspace admission
remains authoritative. No CUDA query, input read, or calibration decision is
made here. A bounded window cannot retain the whole large-job population.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import os

REFERENCE_PIXELS = 6422 * 9600
PROFILE = 'r21-phase-widths-v2'
_WIDTHS = {'sa_detect': 8, 'sa_psf': 16, 'sa_match': 16}


@dataclass(frozen=True)
class BatchPlan:
    pixels: int
    frames: int
    headroom_bytes: int
    detector_bytes: int
    cpu_threads: int

    def width(self, phase: str, remaining: int) -> int:
        if phase not in _WIDTHS:
            raise ValueError('unknown adaptive phase: ' + phase)
        # Limit image working-set growth on larger cameras. Smaller images
        # keep the observed width until another measured profile is available.
        scale = min(1.0, REFERENCE_PIXELS / self.pixels)
        proposed = max(1, int(_WIDTHS[phase] * scale))
        if phase == 'sa_detect':
            proposed = min(proposed, self.cpu_threads)
        return min(proposed, max(1, remaining))

    @property
    def resident_measurements(self) -> bool:
        # Two image versions + preparation workers + output/scratch planes.
        # This only permits the existing cohort path when the entire small
        # population fits; large jobs retain R20's one-frame last-use flow.
        population = 2 * self.pixels * 4 * self.frames
        workspace = max(min(4, self.cpu_threads) * self.detector_bytes,
                        8 * self.pixels * 4)
        return population + workspace <= self.headroom_bytes

    @property
    def registration_window(self) -> int:
        # At most sixteen sources reach a compute barrier. Their read views
        # already exist; only CPU catalogs/solutions are added. Leave 7/8 of
        # the accounting domain for resident frames and later operators.
        capacity = self.headroom_bytes // max(1, 8 * self.pixels * 4)
        return max(1, min(16, self.frames, capacity))

    @property
    def measurement_window(self) -> int:
        # Bounded rolling images, not a whole-job measurement barrier. Native
        # preparation/PSF still shrink against actual current workspace fits.
        capacity = max(1, self.headroom_bytes // (self.detector_bytes + 2*self.pixels*4))
        width = 1 << min(4, capacity.bit_length()-1)
        return min(self.frames, width)

    @property
    def ln_window(self) -> int:
        return min(16, self.frames) if self.resident_measurements else 1

    def audit(self) -> dict:
        return {'profile': PROFILE, 'image_pixels': self.pixels,
                'source_count': self.frames, 'operator_headroom_bytes': self.headroom_bytes,
                'detector_workspace_bytes': self.detector_bytes, 'cpu_threads': self.cpu_threads,
                'resident_measurements': self.resident_measurements,
                'registration_window': self.registration_window, 'ln_window': self.ln_window,
                'measurement_window': self.measurement_window,
                'phase_widths': {phase: self.width(phase, self.frames) for phase in _WIDTHS},
                'actual_width': 'bounded again by current workspace and input residency',
                'science_changed': False}


def plan_batches(store, shape, frames, *, detector_bytes, cpu_threads=None) -> BatchPlan:
    from glass.engine.wbpp_job_runtime import operator_gpu_headroom
    if len(shape) != 2 or any(type(n) is not int or n <= 0 for n in shape):
        raise ValueError('batch plan requires a positive mono image shape')
    if type(frames) is not int or frames < 1 or type(detector_bytes) is not int or detector_bytes < 1:
        raise ValueError('batch plan requires positive frame/workspace counts')
    threads = max(1, cpu_threads if cpu_threads is not None else os.cpu_count() or 1)
    return BatchPlan(math.prod(shape), frames, operator_gpu_headroom(store), detector_bytes, threads)
