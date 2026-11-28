"""Reconstruct the Windows R21 portable payload and verify each member against its release pin."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SITE = "runtime/Lib/site-packages/"
NATIVE = "_glass_wbpp_native.cp312-win_amd64.pyd"
TEMPLATES = {"run-wbpp.py", "native_build.json", "README.txt", "run-wbpp.cmd", "glass-agent.cmd"}


def source_for(name, base, native):
    module = name.removeprefix(SITE)
    if name == SITE + NATIVE:
        return native, False
    if name.startswith(SITE) and (module.startswith("glass/") or module == "glass_cuda.py"):
        return REPO / "src" / module, True
    if name in TEMPLATES:
        return HERE / name, True
    if name == "job.example.json":
        return REPO / "packaging/wbpp_portable_request.example.json", True
    return base / name, False


def member_bytes(name, pin, base, native):
    path, checkout_text = source_for(name, base, native)
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() == pin["sha256"]:
        return data
    # A checkout may use LF on a platform where the distributed file used CRLF.
    if checkout_text and path.suffix.lower() in {".py", ".js", ".json", ".txt", ".cmd"}:
        lf = data.replace(b"\r\n", b"\n")
        for alternative in (lf, lf.replace(b"\n", b"\r\n")):
            if hashlib.sha256(alternative).hexdigest() == pin["sha256"]:
                return alternative
    raise ValueError(f"R21 digest mismatch for {name} (input {path})")


def add_member(archive, name, data):
    info = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
    info.create_system = 3
    info.external_attr = (0o40755 if name.endswith("/") else 0o100644) << 16
    archive.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=6)


def assemble(base, native, output, rebuilt=False):
    lock = json.loads((HERE / "payload.lock.json").read_bytes())
    files = dict(lock["files"])
    build_info = None
    if rebuilt:
        with native.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        files[SITE + NATIVE] = {"bytes": native.stat().st_size, "sha256": digest}
        build_info = json.dumps({"source_commit": lock["native_build_source_commit"],
                                 "native_sha256": digest, "origin": "caller-supplied rebuild"},
                                indent=2).encode("ascii")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as staging:
        temporary = Path(staging) / "release.zip"
        release = lock["release"] + ("-rebuild-" + digest[:12] if rebuilt else "")
        prefix = release + "/"
        with ZipFile(temporary, "w") as archive:
            for name, pin in sorted(files.items()):
                if rebuilt and name in {"native_build.json", "README.txt"}:
                    data = (build_info if name == "native_build.json" else
                            f"GLASS R21 source rebuild. Native SHA-256 {digest}\n".encode("ascii"))
                    files[name] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
                else:
                    data = member_bytes(name, pin, base, native)
                add_member(archive, prefix + name, data)
            example = (HERE / "request.example.json").read_bytes().replace(b"\r\n", b"\n")
            launcher = (HERE / "r21.cmd").read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
            for name, data in (("request.r21.json", example), ("r21.cmd", launcher)):
                add_member(archive, prefix + name, data)
                files[name] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
            add_member(archive, prefix + "temp/", b"")
            manifest = {**lock, "release": release, "files": files,
                        "native_origin": "source rebuild" if rebuilt else "production binary",
                        "target_gpu": "sm120"}
            add_member(archive, prefix + "candidate_manifest.json",
                       json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8"))
        with temporary.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        # Publish only a finished file. A competing build cannot overwrite it.
        os.link(temporary, output)
    return digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-release", required=True, type=Path, help="Extracted R20 portable directory containing runtime/")
    parser.add_argument("--native", required=True, type=Path, help="Pinned R21 CPython 3.12 WBPP extension")
    parser.add_argument("--out", required=True, type=Path, help="New ZIP on NTFS")
    parser.add_argument("--rebuilt-native", action="store_true",
                        help="Package a fresh bb67d09e build under its own binary fingerprint")
    args = parser.parse_args()
    print(assemble(args.base_release, args.native, args.out, args.rebuilt_native), args.out)


if __name__ == "__main__":
    main()
