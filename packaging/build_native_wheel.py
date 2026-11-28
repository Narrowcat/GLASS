"""Package an already validated Windows CUDA extension as an installable wheel.

Does not compile or guess DLL dependencies. Pass required redistributable DLLs
explicitly, then validate installation with the CUDA toolkit absent from PATH.
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import zipfile


def build(
    native: Path, dlls: list[Path], output: Path, version: str,
    wbpp_native: Path | None = None,
    expected_wbpp_sha256: str | None = None,
) -> Path:
    match = re.fullmatch(r"_glass_cuda_native\.(cp\d+)-(win_amd64)\.pyd", native.name)
    if not match:
        raise ValueError("Expected a CPython Windows x64 _glass_cuda_native extension.")
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+(?:a[0-9]+)?", version):
        raise ValueError("Expected a release or alpha version.")
    python, platform = match.groups()
    tag = f"{python}-{python}-{platform}"
    dist = f"glass_cuda_native-{version}.dist-info"
    files: dict[str, bytes] = {native.name: native.read_bytes()}
    modules = ["_glass_cuda_native"]
    if expected_wbpp_sha256 is not None and wbpp_native is None:
        raise ValueError("An expected WBPP hash requires a WBPP native extension.")
    if wbpp_native is not None:
        wbpp_match = re.fullmatch(r"_glass_wbpp_native\.(cp\d+)-(win_amd64)\.pyd", wbpp_native.name)
        if not wbpp_match or wbpp_match.groups() != match.groups():
            raise ValueError("WBPP native extension must have the same CPython/Windows ABI.")
        files[wbpp_native.name] = wbpp_native.read_bytes()
        actual_digest = hashlib.sha256(files[wbpp_native.name]).hexdigest()
        if expected_wbpp_sha256 is not None and actual_digest != expected_wbpp_sha256.lower():
            raise ValueError("WBPP native extension does not match the approved SHA-256.")
        modules.append("_glass_wbpp_native")
    for path in dlls:
        if path.suffix.lower() != ".dll" or path.name in files:
            raise ValueError(f"Invalid or duplicate DLL: {path}")
        files[path.name] = path.read_bytes()
    files[f"{dist}/METADATA"] = (
        "Metadata-Version: 2.1\nName: glass-cuda-native\n"
        f"Version: {version}\nSummary: GLASS optional prebuilt CUDA extension\n"
        f"Requires-Dist: glass-stack == {version}\n\n"
        "Prebuilt native artifact; validate before release; requires a compatible NVIDIA driver.\n"
    ).encode()
    files[f"{dist}/WHEEL"] = (
        f"Wheel-Version: 1.0\nGenerator: glass-native-wheel\nRoot-Is-Purelib: false\nTag: {tag}\n"
    ).encode()
    manifest = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    files[f"{dist}/native_manifest.json"] = (json.dumps({
        "binary_provenance": "prebuilt; validate alongside the paired core wheel",
        "modules": modules,
        "sha256": manifest,
    }, indent=2)+"\n").encode()
    license_path = Path(__file__).resolve().parents[1] / "LICENSE"
    files[f"{dist}/licenses/LICENSE"] = license_path.read_bytes()
    records = io.StringIO(newline="")
    writer = csv.writer(records, lineterminator="\n")
    for name, data in sorted(files.items()):
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
        writer.writerow([name, "sha256="+digest, len(data)])
    writer.writerow([f"{dist}/RECORD", "", ""])
    files[f"{dist}/RECORD"] = records.getvalue().encode()
    output.mkdir(parents=True, exist_ok=True)
    target = output / f"glass_cuda_native-{version}-{tag}.whl"
    if target.exists():
        raise FileExistsError(target)
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in sorted(files.items()):
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, data)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--wbpp-native", type=Path,
                        help="Paired WBPP CUDA .pyd with the same CPython/Windows ABI")
    parser.add_argument("--runtime-dll", type=Path, action="append", default=[])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--expected-wbpp-sha256",
                        help="Refuse a binary changed since numerical validation")
    args = parser.parse_args()
    print(build(args.native, args.runtime_dll, args.out, args.version, args.wbpp_native,
                args.expected_wbpp_sha256))


if __name__ == "__main__":
    main()
