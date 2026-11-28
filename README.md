# GLASS

GLASS calibrates, measures, aligns, and stacks deep-sky images. The Python engine handles FITS/XISF metadata and processing requests. Native CUDA modules perform the GPU work.

## R21 Windows baseline

The Windows x64 R21 portable package includes Python, dependencies, and the CUDA extension. FP64 on the RTX PRO 6000 Blackwell (SM120) is the verified target. Extract the package to a writable directory and use a fresh output directory for each run.

~~~powershell
.\glass-agent.cmd wbpp-independent-schema
$env:GLASS_WBPP_PRECISION = 'all=fp64'
.\r21.cmd --request C:\astro\job.json --output C:\astro\jobs\target-01\output
~~~

Use the included request as a starting point. List the calibration and light frames for your data and point any explicit reference at an absolute path. GLASS reads the original images and writes intermediates and products under the job directory.

- [R21 packaging, validation, and known issues](releases/r21/README.md)
- [Request example](releases/r21/request.example.json)
- [WBPP request and Python API](docs/wbpp_independent_api.md)
- [Project overview](docs/project_overview.md)

## Development

~~~powershell
py -3.12 -m pip install -e ".[dev,report]"
glass doctor --allow-cpu-only
py -3.12 -m pytest
~~~

The glass CLI also exposes metadata scanning, planning, and report generation. See [the command API](docs/agent_api.md) for JSON entry points. The independent WBPP CUDA build is documented with the R21 package.

## Source and validation history

This baseline was prepared from release candidate e0956758. The production Python and CUDA source pins and their validation evidence are recorded under releases/r21. Earlier experimental checkpoints are retained with the development repository archive. Historical documents refer to their original runs/checkpoints paths.
