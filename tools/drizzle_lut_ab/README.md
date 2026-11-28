# Drizzle overlap-table A/B harness

Standalone check that `glass_wbpp_drizzle_accumulate` gives bitwise identical
sums/weights with and without the exact caches (`WbppDrizzleAcceleration`).
It needs no Python module: build it once against the previous kernel source
and once against the current one (`-DNEW_LUT`), then compare the printed
`digest=` values for identical arguments.

    nvcc -O3 -std=c++17 --fmad=false -arch=<sm> -Icpp/include -I<old-dir> \
         harness.cu <old-dir>/wbpp_drizzle_integration_kernels.cu -o old.exe
    nvcc -O3 -std=c++17 --fmad=false -arch=<sm> -Icpp/include -DNEW_LUT \
         harness.cu cpp/cuda/wbpp_drizzle_integration_kernels.cu -o new.exe

`<old-dir>` holds `wbpp_drizzle_integration_kernels.cu` and
`wbpp_drizzle_integration.hpp` from the base commit (09207cbe). Arguments:

    W H scale shrink kernel theta_deg ripple_px has_ln has_rejection fast_mapping rows out.bin|-

Environment: `ACCEL=none|lut|ln` disables caches in the new build, and
`CFA=1` runs a 2x2 RGGB three-channel output. The synthetic geometry is a
rotation plus a few-pixel ripple, sampled per output pixel like the TPS grid.

Witness on an RTX 4060 Ti (sm_89, CUDA 12.8, MSVC 14.29): 185 small
combinations (kernels 0/1/2 x scales 1/1.5/2/3 x shrinks 0.9/1/0.5 x five
rotations, plus homography, no-LN/no-rejection and kernels 3/4/6), six CFA
cases, and a 9600x6422 -> 19200x12844 frame (scale 2, shrink 0.9, square
kernel, mono LN, rejection, fast TPS mapping) were digest-identical, and the
full-size outputs byte-identical. Full-size accumulate: 2678ms -> 452ms
(table only 845ms, LN rows only 2258ms), plus a 123ms one-time table build.

## Chunk-lifecycle emulator (`flow.cu`)

Replays `DrizzleWorkspace::accumulate_distortion_rows` for whole frames with
the production kernels: `flow.exe rows frames mode theta_deg`. Build it with
`cpp/cuda/wbpp_warp_grid_kernels.cu`.
- Mode 0 is the previous lifecycle. Every chunk does a host wait, a reserve
  (`cudaMemGetInfo`), and query/centers/edges/LN-row allocations; geometry is
  three passes that re-pad the grid. Each buffer retires like
  `WbppDeviceTensorStorage` (event sync, a short-lived nonblocking stream,
  `cudaFreeAsync`, stream sync, destroy).
- Mode 1 is the current lifecycle: frame-lifetime buffers, one grid pad per
  frame, fused fast geometry, and no per-chunk host wait. The validity
  read-back still precedes every accumulate.

RTX 4060 Ti, 9600x6422 -> 19200x12844, LN + rejection, 54-row chunks:

| | mode 0 | mode 1 |
|---|---|---|
| 3 frames: allocations | 2856 | 9 |
| 3 frames: host syncs | 1431 | 720 |
| 3 frames: ms/frame | 1573 | 794 |
| 23 degrees, 2 frames: ms/frame | 1640 | 887 |

Final sums/weights digests are identical in each case. 64-row chunks give no
further gain in mode 1. An earlier per-chunk comparison found every chunk's
centers/edges bitwise equal to the three-pass geometry (0 of 476 buffers).

## Angle index prefilter

`lut_angle()` returns the F64 angle index from a Float32 `atan2f` estimate
when the estimate is provably far from every rounding and wrap boundary, and
otherwise evaluates the F64 expression. RTX 4060 Ti, `harness.cu`, compared
with the frame-lifetime version:

| 9600x6422 -> 19200x12844, LN + rejection | accumulate before | after |
|---|---|---|
| 0.37 degrees | 452 ms | 397 ms |
| 23 degrees | 542 ms | 483 ms |

Both full-size digests (4e0fc00e9af3a8b3, bc29f64a040b41ea), all 185 coverage
cases (scales, drop sizes, kernels, rotations including 44.9, 89.95 and 135
degrees) and four CFA cases are identical.
