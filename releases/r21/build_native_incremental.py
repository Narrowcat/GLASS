"""Rebuild the production Sn kernel and link it with the authenticated R20 objects."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig

PIN = Path(__file__).with_name("evidence") / "native-build.json"
KERNEL = "wbpp_final_integration_kernels.cu"


def verify_native_source(source):
    lock = Path(__file__).with_name("native-source.lock.json")
    objects = json.loads(lock.read_bytes())["git_objects"]
    for path, expected in objects.items():
        actual = subprocess.check_output(
            ["git", "rev-parse", "--verify", f"HEAD:{path}"], cwd=source, text=True
        ).strip()
        if actual != expected:
            raise ValueError(f"Unexpected object for R21 native source {path}: {actual}")
    subprocess.run(
        ["git", "diff", "--exit-code", "--quiet", "HEAD", "--", *objects],
        cwd=source, check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="Git checkout with the pinned R21 native sources")
    parser.add_argument("--base-build", required=True, type=Path, help="R20 CMake binary directory")
    parser.add_argument("--cuda", required=True, type=Path, help="CUDA 13.2 toolkit directory")
    parser.add_argument("--out", required=True, type=Path, help="New scratch/output directory")
    args = parser.parse_args()
    import pybind11

    src = args.source.resolve(strict=True)
    out = args.out.resolve()
    pin = json.loads(PIN.read_bytes())
    if os.name != "nt" or sys.version_info[:2] != (3, 12):
        parser.error("Use Windows CPython 3.12 x64 in the VS x64 developer shell")
    verify_native_source(src)
    cuda = args.cuda.resolve(strict=True)
    version = subprocess.check_output([str(cuda / "bin/nvcc.exe"), "--version"], text=True)
    if "release 13.2," not in version:
        parser.error("Expected CUDA 13.2")
    objects = []
    out.mkdir(parents=True, exist_ok=False)
    for entry in pin["objects"]:
        relative = Path(entry["name"])
        target = out / relative.name
        if relative.name != KERNEL + ".obj":
            shutil.copyfile(args.base_build / relative, target)
            with target.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != entry["sha256"]:
                    raise ValueError(f"Incorrect R20 object: {relative}")
        objects.append(target)
    subprocess.run([str(cuda / "bin/nvcc.exe"), "-std=c++17", "-O2", "-DNDEBUG",
                    "-DCUDA_API_PER_THREAD_DEFAULT_STREAM=1", "-DGLASS_WBPP_PER_THREAD_COMPUTE=1",
                    "-DPy_NO_LINK_LIB", "-D_glass_wbpp_native_EXPORTS", "--default-stream=per-thread",
                    "--fmad=false", "--threads=1", "--allow-unsupported-compiler",
                    "-Xcompiler=/MD", "-Xcompiler=/O2", "-Xcompiler=/Ob2", "-Xcompiler=/Zc:preprocessor",
                    "--generate-code=arch=compute_89,code=[sm_89]",
                    "--generate-code=arch=compute_120,code=[sm_120]",
                    "--generate-code=arch=compute_120,code=[compute_120]",
                    "-I", str(src / "cpp/include"), "-I", sysconfig.get_path("include"),
                    "-I", pybind11.get_include(), "-c", str(src / "cpp/cuda" / KERNEL),
                    "-o", KERNEL + ".obj"], cwd=out, check=True)
    binary = out / "_glass_wbpp_native.cp312-win_amd64.pyd"
    command = ["link.exe", "/nologo", "/DLL", "/MACHINE:X64", "/INCREMENTAL:NO", "/LTCG",
               "/OUT:" + binary.name, *[p.name for p in objects], "/LIBPATH:" + str(cuda / "lib/x64"),
               str(Path(sys.base_prefix) / "libs/python312.lib"), "cudadevrt.lib", "cudart.lib",
               "kernel32.lib", "user32.lib", "gdi32.lib", "winspool.lib", "shell32.lib",
               "ole32.lib", "oleaut32.lib", "uuid.lib", "comdlg32.lib", "advapi32.lib"]
    subprocess.run(command, cwd=out, check=True)
    with binary.open("rb") as stream:
        print(hashlib.file_digest(stream, "sha256").hexdigest(), binary)


if __name__ == "__main__":
    main()
