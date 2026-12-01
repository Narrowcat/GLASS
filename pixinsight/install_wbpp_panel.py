"""Generate an entry point linking to the WBPP panel installed with PixInsight."""
from argparse import ArgumentParser
import json
from pathlib import Path


def install(pixinsight, python, destination, *, state_dir=None):
    from astropy.io import fits
    import numpy as np

    here = Path(__file__).resolve().parent
    pixinsight, python, destination = (Path(path).resolve() for path in (pixinsight, python, destination))
    vendor = pixinsight / "src" / "scripts" / "BatchPreprocessing" / "BPP-Main.js"
    if not vendor.is_file():
        raise FileNotFoundError(vendor)
    if not python.is_file():
        raise FileNotFoundError(python)
    if destination.suffix.lower() != ".js":
        raise ValueError("Choose a .js destination for the GLASS PixInsight script")
    if destination.is_relative_to(pixinsight):
        raise ValueError("Install the GLASS entry point in a user script directory")
    adapter = here / "glass_wbpp_panel.js"
    control_directory = Path(state_dir).resolve() if state_dir is not None else destination.parent / ".glass-state"
    control_directory.mkdir(parents=True, exist_ok=True)
    probe = control_directory / "fits_orientation.fits"
    if not probe.exists():
        fits.PrimaryHDU(np.asarray([[32768, 32768], [16384, 16384]], dtype=np.uint16)).writeto(probe)
    configuration = {
        "python": python.as_posix(), "bridge": (here / "glass_agent_bridge.py").as_posix(),
        "controlRoot": control_directory.as_posix(),
        "orientationProbe": probe.as_posix(),
    }
    entry = "\n".join((
        "#engine v8",
        "#feature-id GLASS : Preprocessing > GLASS",
        "#feature-info GLASS image calibration, registration and integration.",
        "#include " + json.dumps(vendor.as_posix(), ensure_ascii=False),
        "#include " + json.dumps(adapter.as_posix(), ensure_ascii=False),
        "glassPanelMain(" + json.dumps(configuration, ensure_ascii=False) + ");",
        "",
    ))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(entry)
    return destination


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--pixinsight", required=True, type=Path)
    parser.add_argument("--python", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--state-dir", type=Path, help="Persistent settings and reference cache directory")
    args = parser.parse_args()
    print(install(args.pixinsight, args.python, args.output, state_dir=args.state_dir))


if __name__ == "__main__":
    main()
