"""Lossless, explicit boundaries around the existing independent CUDA pipeline."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np

STAGE_SCHEMA = "glass-calibrated-frames-v1"
MULTI_GROUP = "multi_group"
MODES = ("raw", MULTI_GROUP, "calibrate_only", "post_calibrated", "post_registered", "post_normalized")
CONTINUATIONS = ("post_calibrated", "post_registered", "post_normalized")
STOP_MODES = {
    "calibration": (MULTI_GROUP,),
    "frame_selection": ("raw", MULTI_GROUP, "post_calibrated"),
    "registration": ("raw", MULTI_GROUP, "post_calibrated"),
    "local_normalization": ("raw", MULTI_GROUP, "post_calibrated", "post_registered"),
}
# Explicit Master roles: the calibration group type each one replaces and its valid states.
MASTER_ROLES = {"bias": "bias", "dark": "dark", "dark_flat": "dark", "flat": "flat"}
MASTER_STATES = {"bias": {"integrated"}, "dark": {"bias_included", "bias_subtracted"},
                 "dark_flat": {"bias_included", "bias_subtracted"}, "flat": {"calibrated"}}
CHANNEL_ALIASES = {"l": "L", "lum": "L", "h": "H", "ha": "H", "o": "O", "oiii": "O", "s": "S", "sii": "S", "r": "R", "red": "R", "g": "G", "green": "G", "b": "B", "blue": "B"}


def safe_source_id(value):
    reserved = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", value) and value.split(".")[0].upper() not in reserved


def stage_parameters(parameters, processing):
    if processing.get("mode") == "calibrate_only" or processing.get("stop_after") == "calibration":
        return {**parameters, "imageRegistration": False, "localNormalization": False,
                "integrate": False, "frameSelectionEnabled": False}
    return parameters


def processing_schema():
    from glass.cpu.debayer import BAYER_PATTERNS

    sid = {"type": "string", "pattern": "^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$"}
    path = {"type": "string", "minLength": 1, "description": "Absolute API path; portable/service JSON resolves relative paths against that JSON."}
    checksum = {"type": "string", "pattern": "^[0-9a-fA-F]{64}$"}
    cfa_spec = {"type": "object", "additionalProperties": False, "properties": {
        "pattern": {"enum": ["auto", *BAYER_PATTERNS], "default": "auto"},
        "output": {"enum": ["rgb", "channels", "both"], "default": "rgb"},
        "method": {"enum": ["bilinear", "vng", "superpixel"], "default": "bilinear"},
        "channels": {"type": "array", "minItems": 1, "uniqueItems": True, "items": {"enum": list("RGB")}},
        "preserve_white_balance": {"type": "boolean", "default": False},
    }}
    raw = {"type": "object", "additionalProperties": False, "required": ["source_id", "path"],
           "properties": {"source_id": sid, "path": path, "cfa": {"anyOf": [cfa_spec, {"const": False}]}, "metadata": {
               "type": "object", "additionalProperties": False,
               "description": "Explicit per-frame classification overrides, without changing the FITS file.",
               "properties": {
                   "image_type": {"enum": ["bias", "dark", "flat", "light"]},
                   "filter": {"type": "string", "minLength": 1},
                   "binning": {"type": "integer", "minimum": 1},
                   "exposure_s": {"type": "number", "minimum": 0, "maximum": 1e12},
                   "is_master": {"type": "boolean"},
                   "master_state": {"enum": ["integrated", "bias_included", "bias_subtracted", "calibrated"]},
               }}}}
    masters = {}
    for role, states in MASTER_STATES.items():
        masters[role] = {"type": "object", "additionalProperties": False,
            "required": ["path", "state"] + (["exposure_s"] if MASTER_ROLES[role] == "dark" else []),
            "properties": {"path": path, "state": {"enum": sorted(states)}, "sha256": checksum,
                "image_index": {"type": "integer", "const": 0}, "exposure_s": {"type": "number", "exclusiveMinimum": 0}}}
    return {"type": "object", "additionalProperties": False, "properties": {
        "mode": {"enum": list(MODES), "default": "raw"},
        "cfa": cfa_spec,
        "identity": {"type": "object", "additionalProperties": False, "required": ["target", "field", "channel"],
            "properties": {key: {"type": "string", "minLength": 1} for key in ("target", "field", "channel")}},
        "frames": {"type": "array", "description": "Raw/calibrate_only: ordered {source_id,path} inputs. post_calibrated: a complete permutation of all producer IDs or producer order. Registered and LN continuations retain the exact producer order.",
            "items": {"anyOf": [sid, raw]}},
        "allowed_original_filters": {"type": "array", "minItems": 1, "uniqueItems": True, "items": {"type": "string"},
            "description": "Explicit accepted original FILTER values; all must map to identity.channel through L/Lum, H/Ha, O/OIII, S/SII, R/Red, G/Green, B/Blue. No unknown filter mixing."},
        "master_inputs": {"type": "object", "additionalProperties": False, "properties": masters,
            "description": "Explicit Masters bound by role. bias and flat replace raw groups of that type. dark is bound to the Light group; dark_flat is bound to the raw Flat group. Every role is optional: a missing role falls back to the normal WBPP matching of whatever raw frames are supplied (for example no DarkFlat means Flats use Bias only). dark_flat is ignored, not an error, when the job calibrates no raw Flats (for example with an explicit flat). Raw Dark frames stay available to automatic matching for any group without an explicit dark binding, and are dropped only when no group still needs them. An explicit binding and overrideDark on the same group are rejected. Actual bindings and ignored roles are reported as master_bindings."},
        "producer_manifests": {"type": "array", "minItems": 1, "items": {"type": "object", "additionalProperties": False,
            "required": ["path", "sha256"], "properties": {"path": path, "sha256": checksum, "producer_job_id": sid}}},
        "disabled_post_source_ids": {"type": "array", "uniqueItems": True, "items": sid},
        "degenerate_frame_screening": {"type": "object", "additionalProperties": False, "required": ["weight_ratio", "min_eccentricity"],
            "properties": {"weight_ratio": {"type": "number", "minimum": 1}, "min_eccentricity": {"type": "number", "exclusiveMinimum": 0, "maximum": 1}},
            "description": "post_calibrated only, opt-in. Before frame selection, disable frames whose PSFSignalWeight >= weight_ratio x the run median (over frames with a PSFSignalWeight, at least three) and whose eccentricity >= min_eccentricity. They take no part in weighting, minWeight or reference selection, so the result equals WBPP on the remaining frames. Then, fail-only: if frame selection keeps fewer than 3 frames and each kept frame has PSFSignalWeight >= weight_ratio x the run median, those frames are disabled and selection runs again (reason weight_outlier). Excluded frames are reported as degenerate_frame_exclusions with their reason."},
        "ln_composition_guard": {"type": "object", "additionalProperties": False, "required": ["min_iou"],
            "properties": {"min_iou": {"type": "number", "exclusiveMinimum": 0, "maximum": 1}},
            "description": "post_calibrated only, opt-in. After registration, group the registered frames by their footprint on the reference canvas (from each registration matrix; frames whose footprints overlap with intersection over union >= min_iou share a group). If the channel holds more than one composition group, LocalNormalization is not run and the frames are integrated exactly as WBPP with localNormalization=false: LN produces dark bands and bright blobs near the large no-data regions of mixed compositions. The groups and the decision are reported as ln_composition_guard."},
        "stop_after": {"enum": list(STOP_MODES),
            "description": "Keep the requested upstream settings and stop at a completed boundary. Frame selection emits a measurement receipt. Registration and LN emit typed continuation manifests."}},
        "allOf": [{"if": {"properties": {"mode": {"enum": ["calibrate_only", "post_calibrated"]}}, "required": ["mode"]}, "then": {"required": ["identity"]}},
                  {"if": {"properties": {"mode": {"enum": list(CONTINUATIONS)}}, "required": ["mode"]},
                   "then": {"required": ["producer_manifests"], "properties": {"frames": {"items": sid, "uniqueItems": True},
                                                                                "master_inputs": {"maxProperties": 0}}},
                   "else": {"properties": {"frames": {"items": raw}, "producer_manifests": {"maxItems": 0}}}},
                  {"if": {"properties": {"mode": {"enum": ["post_registered", "post_normalized"]}}, "required": ["mode"]},
                   "then": {"properties": {"producer_manifests": {"maxItems": 1}}}},
                  *[{"if": {"properties": {"stop_after": {"const": stage}}, "required": ["stop_after"]},
                     "then": {"properties": {"mode": {"enum": list(modes)}}}} for stage, modes in STOP_MODES.items()]]}


def fail(message, code="invalid_stage_input"):
    from glass.wbpp_independent_contract import IndependentContractError
    raise IndependentContractError(code, message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def _path(value):
    if not isinstance(value, str) or not Path(value).is_absolute() or "\0" in value:
        fail("Stage paths must be explicit absolute paths")
    return str(Path(value).resolve())


def normalize_cfa(value):
    from glass.cpu.debayer import BAYER_PATTERNS

    if not isinstance(value, dict) or set(value) - {"pattern", "output", "method", "channels", "preserve_white_balance"}:
        fail("CFA settings accept pattern, output, method, channels and preserve_white_balance")
    result = deepcopy(value)
    pattern, output = result.setdefault("pattern", "auto"), result.setdefault("output", "rgb")
    if pattern not in ("auto", *BAYER_PATTERNS) or output not in ("rgb", "channels", "both"):
        fail("CFA requires auto or a 2x2 Bayer pattern and rgb, channels or both output")
    if result.get("method", "bilinear") not in ("bilinear", "vng", "superpixel"):
        fail("Invalid Debayer method")
    if "channels" in result:
        channels = result["channels"]
        if (not isinstance(channels, list) or not channels or any(c not in ("R", "G", "B") for c in channels)
                or len(set(channels)) != len(channels)):
            fail("CFA output channels must be a nonempty subset of R, G and B")
        result["channels"] = [c for c in "RGB" if c in channels]
    if "preserve_white_balance" in result and type(result["preserve_white_balance"]) is not bool:
        fail("preserve_white_balance must be boolean")
    return result


def normalize_processing(value):
    if not isinstance(value, dict) or set(value) - {"mode", "cfa", "identity", "frames", "master_inputs", "producer_manifests", "allowed_original_filters",
                                                    "degenerate_frame_screening", "ln_composition_guard", "stop_after", "disabled_post_source_ids"}:
        fail("Unknown processing field")
    result = deepcopy(value)
    mode = result.setdefault("mode", "raw")
    if mode not in MODES:
        fail("Unknown processing mode")
    if "disabled_post_source_ids" in result:
        disabled = result["disabled_post_source_ids"]
        if (mode != MULTI_GROUP or not isinstance(disabled, list) or any(not safe_source_id(sid) for sid in disabled)
                or len(set(disabled)) != len(disabled)):
            fail("disabled_post_source_ids must be a unique list of raw IDs on a multi_group request")
    if "cfa" in result:
        result["cfa"] = normalize_cfa(result["cfa"])
    identity = result.get("identity")
    if identity is not None or mode in ("calibrate_only", "post_calibrated"):
        if not isinstance(identity, dict) or set(identity) != {"target", "field", "channel"} or any(
                not isinstance(v, str) or not v.strip() for v in identity.values()):
            fail("identity requires explicit target, field and channel strings")
    allowed = result.get("allowed_original_filters")
    if allowed is not None and (not isinstance(identity, dict) or not isinstance(allowed, list) or not allowed or
            any(not isinstance(f, str) or CHANNEL_ALIASES.get(f.strip().casefold()) != CHANNEL_ALIASES.get(identity["channel"].strip().casefold())
                or f.strip().casefold() not in CHANNEL_ALIASES for f in allowed) or len(set(allowed)) != len(allowed)):
        fail("allowed_original_filters must be explicit known aliases of identity.channel")
    rows = result.get("frames", [])
    if not isinstance(rows, list):
        fail("processing.frames must be an ordered list")
    if mode in CONTINUATIONS:
        if any(not safe_source_id(sid) for sid in rows) or len({sid.casefold() for sid in rows}) != len(rows):
            fail("Post processing.frames must be a unique ordered source_id list")
    ids, paths = set(), set()
    for row in ([] if mode in CONTINUATIONS else rows):
        if not isinstance(row, dict) or set(row) - {"source_id", "path", "metadata", "cfa"} or not safe_source_id(row.get("source_id")):
            fail("Each explicit frame needs a safe global source_id and path")
        row["path"] = _path(row.get("path"))
        if "metadata" in row:
            _validate_frame_metadata(row["metadata"])
        if "cfa" in row:
            if mode != MULTI_GROUP:
                fail("Per-frame CFA settings require a multi_group request")
            if row["cfa"] is not False:
                row["cfa"] = normalize_cfa(row["cfa"])
        key = row["source_id"].casefold()
        if key in ids or row["path"].casefold() in paths:
            fail("Duplicate explicit frame identity or file")
        ids.add(key)
        paths.add(row["path"].casefold())
    masters = result.get("master_inputs", {})
    if not isinstance(masters, dict) or set(masters) - set(MASTER_ROLES):
        fail("master_inputs accepts bias, dark, dark_flat and flat")
    for role, entry in masters.items():
        if not isinstance(entry, dict) or set(entry) - {"path", "sha256", "image_index", "state", "exposure_s"}:
            fail("Unknown Master input field")
        entry["path"] = _path(entry.get("path"))
        allowed = MASTER_STATES[role]
        if entry.get("state") not in allowed:
            fail(f"Master {role} state must be one of {sorted(allowed)}")
        if Path(entry["path"]).suffix.lower() == ".xisf" and entry.get("image_index") != 0:
            fail("XISF Master input requires explicit image_index=0")
        if "image_index" in entry and (type(entry["image_index"]) is not int or entry["image_index"] != 0):
            fail("Only explicit image zero is supported")
        if MASTER_ROLES[role] == "dark" and (type(entry.get("exposure_s")) not in (int, float) or not math.isfinite(entry["exposure_s"]) or entry["exposure_s"] <= 0):
            fail(f"Master {role} requires its actual positive exposure_s")
        if "sha256" in entry and not re.fullmatch("[0-9a-fA-F]{64}", str(entry["sha256"])):
            fail("Invalid Master SHA256")
    producers = result.get("producer_manifests", [])
    if mode in CONTINUATIONS:
        if masters or not isinstance(producers, list) or not producers:
            fail("Continuations require producer_manifests without Masters")
        for entry in producers:
            if not isinstance(entry, dict) or set(entry) - {"path", "sha256", "producer_job_id"} or not re.fullmatch("[0-9a-fA-F]{64}", str(entry.get("sha256", ""))):
                fail("Each producer manifest requires path and SHA256")
            entry["path"] = _path(entry.get("path"))
            if "producer_job_id" in entry and not safe_source_id(entry["producer_job_id"]):
                fail("Producer job identity has an invalid format")
    elif producers:
        fail("Producer manifests apply only to continuation modes")
    screening = result.get("degenerate_frame_screening")
    if screening is not None:
        number = lambda v: type(v) in (int, float) and math.isfinite(v)
        if mode != "post_calibrated":
            fail("degenerate_frame_screening applies only to post_calibrated")
        if (not isinstance(screening, dict) or set(screening) != {"weight_ratio", "min_eccentricity"}
                or not number(screening["weight_ratio"]) or screening["weight_ratio"] < 1
                or not number(screening["min_eccentricity"]) or not 0 < screening["min_eccentricity"] <= 1):
            fail("degenerate_frame_screening requires weight_ratio >= 1 and 0 < min_eccentricity <= 1")
    guard = result.get("ln_composition_guard")
    if guard is not None:
        if mode != "post_calibrated":
            fail("ln_composition_guard applies only to post_calibrated")
        value = guard.get("min_iou") if isinstance(guard, dict) else None
        if set(guard if isinstance(guard, dict) else ()) != {"min_iou"} or type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= 1:
            fail("ln_composition_guard requires min_iou in (0, 1]")
    if "stop_after" in result:
        stage = result["stop_after"]
        if not isinstance(stage, str) or mode not in STOP_MODES.get(stage, ()):
            fail("stop_after is not supported for this processing mode")
    return result


def apply_stop_after(plan, stage):
    if not stage:
        return
    stages = plan["stages"]
    if stage == "calibration":
        for key in stages:
            if key not in ("calibration", "masters", "ic_measurements"):
                stages[key] = False
        plan["stop_after"] = stage
        return
    required = {"frame_selection": "measurements", "registration": "registration",
                "local_normalization": "local_normalization"}[stage]
    if not stages[required]:
        fail(f"stop_after={stage} requires the {required} stage")
    plan["stop_after"] = stage
    stages.update(integration=False, image_integration=False, fast_integration=False, drizzle=False,
                  autocrop=False, platesolve=False)
    if stage != "local_normalization":
        stages["local_normalization"] = False
    if stage == "frame_selection":
        stages.update(frame_selection=True, registration=False, reference_selection=False)


def reference_path_aliases(pairs):
    """Bind original and retained paths to source IDs without guessing on duplicates."""
    bindings, ambiguous = {}, set()
    for path, source_id in pairs:
        if not isinstance(path, str) or not Path(path).is_absolute():
            continue
        path = str(Path(path).resolve())
        if path in bindings and bindings[path] != source_id:
            ambiguous.add(path)
            bindings.pop(path)
        elif path not in ambiguous:
            bindings[path] = source_id
    return bindings, ambiguous


def _validate_frame_metadata(value):
    if not isinstance(value, dict) or set(value) - {"image_type", "filter", "binning", "exposure_s", "is_master", "master_state"}:
        fail("Unknown frame metadata property")
    if "is_master" in value and type(value["is_master"]) is not bool:
        fail("Frame is_master must be boolean")
    if "master_state" in value and value["master_state"] not in ("integrated", "bias_included", "bias_subtracted", "calibrated"):
        fail("Invalid Master state")
    if "image_type" in value and value["image_type"] not in ("bias", "dark", "flat", "light"):
        fail("Frame image_type must be bias, dark, flat or light")
    if "filter" in value and (not isinstance(value["filter"], str) or not value["filter"].strip()):
        fail("Frame filter must be a nonempty name")
    if "binning" in value and (type(value["binning"]) is not int or value["binning"] < 1):
        fail("Frame binning must be a positive symmetric integer")
    if "exposure_s" in value:
        exposure = value["exposure_s"]
        if type(exposure) not in (int, float) or not 0 <= exposure <= 1e12:
            fail("Frame exposure_s must be in [0, 1e12]")


def image_spec(path, image_index=0, *, native_samples=False):
    """Inspect image zero without converting or loading a whole image."""
    path = Path(path)
    encoding = None
    if path.suffix.lower() == ".npy":
        with path.open("rb") as stream:
            version = np.lib.format.read_magic(stream)
            from glass.engine.wbpp_npy_input import _header as _npy_header
            shape, fortran, dtype = _npy_header(stream, version)
            offset = stream.tell()
        if fortran:
            fail("Stage artifacts must use row-major storage")
    elif path.suffix.lower() in {".fits", ".fit", ".fts"}:
        from astropy.io import fits
        from glass.engine.wbpp_raw_reader import is_rgb_fits
        with fits.open(path, memmap=True, do_not_scale_image_data=True) as hdus:
            h = hdus[0].header
            rgb = native_samples and is_rgb_fits(h)
            unsigned = native_samples and h.get("BITPIX") == 16 and h.get("BZERO", 0) == 32768
            floating = h.get("BITPIX") in (-32, -64) and h.get("BZERO", 0) == 0
            if (h.get("NAXIS") != 2 and not rgb) or not (unsigned or floating) or h.get("BSCALE", 1) != 1:
                fail("Master FITS must be an unscaled floating-point mono image")
            shape = (int(h["NAXIS2"]), int(h["NAXIS1"]))
            if rgb:
                shape = (3, *shape)
            dtype = np.dtype(">u2" if unsigned else ">f4" if h["BITPIX"] == -32 else ">f8")
            offset = hdus[0].fileinfo()["datLoc"]
            if native_samples:
                encoding = "fits"
    elif path.suffix.lower() == ".xisf":
        from glass.io.xisf_io import read_xisf_image_spec
        spec = read_xisf_image_spec(path, image_index=image_index, validate_extent=native_samples)
        rgb = native_samples and spec.channels == 3 and spec.image_attributes.get("colorSpace", "").casefold() == "rgb"
        if (spec.channels != 1 and not rgb) or (spec.compression or spec.inline_data is not None) and not native_samples:
            fail("Staged XISF requires an uncompressed mono image-zero attachment")
        shape, dtype, offset = spec.shape, spec.dtype, spec.attachment_offset
        if rgb:
            shape = (3, *shape)
        if native_samples:
            encoding = "xisf"
    else:
        fail("Stage images support NPY, floating FITS and XISF image zero")
    if (len(shape) != 2 and not (native_samples and len(shape) == 3 and shape[0] == 3) or min(shape) < 1
            or not (dtype.kind == "f" and dtype.itemsize in (4, 8)
                    or native_samples and dtype.kind == "u" and dtype.itemsize in (1, 2, 4))):
        fail("Stage image must be a Float32/Float64 mono plane")
    if encoding != "xisf" and path.stat().st_size < offset + math.prod(shape) * dtype.itemsize:
        fail("Truncated stage image")
    return {"shape": list(shape), "dtype": dtype.str, "offset": offset,
            **({"encoding": encoding} if encoding else {})}


class FloatImageReader:
    """Bounded native-slot FP32 decoding, preserving the source dtype in provenance.

    Existing calibration kernels consume FP32 Masters. This is their existing
    float conversion, never integer scaling, pedestal adjustment or quantization.
    """
    def __init__(self, path, spec):
        self.path, self.spec = Path(path), spec
        stat = self.path.stat()
        self.snapshot = (stat.st_size, stat.st_mtime_ns)
    def recommended_chunk_bytes(self, path, budget):
        return max(4, (int(budget) - 64) // 6 // 4 * 4)
    def transport_workspace_bytes(self, path, offset, nbytes):
        return 5 * nbytes + 64
    def read_bytes_admitted(self, path, offset, nbytes):
        stat = self.path.stat()
        if (stat.st_size, stat.st_mtime_ns) != self.snapshot:
            fail("Master changed during reading")
        first, end = offset // 4, (offset + nbytes + 3) // 4
        dtype = np.dtype(self.spec["dtype"])
        with self.path.open("rb") as stream:
            stream.seek(self.spec["offset"] + first * dtype.itemsize)
            payload = stream.read((end - first) * dtype.itemsize)
        if len(payload) != (end - first) * dtype.itemsize:
            raise OSError("Short floating image read")
        stat = self.path.stat()
        if (stat.st_size, stat.st_mtime_ns) != self.snapshot:
            fail("Master changed during reading")
        value = np.asarray(np.frombuffer(payload, dtype), dtype=np.float32)
        if not np.isfinite(value).all():
            fail("Non-finite Master samples")
        return value.view(np.uint8)[offset - first * 4:offset - first * 4 + nbytes].copy()
    read_bytes = read_bytes_admitted


def applicable_master_roles(masters, raw_types):
    """Roles that have a consumer in this job; the rest are ignored, never forced."""
    ignored = {}
    if "dark_flat" in masters and ("flat" in masters or "flat" not in raw_types):
        ignored["dark_flat"] = "no raw Flat frames are calibrated in this job"
    return {role: entry for role, entry in masters.items() if role not in ignored}, ignored


def master_bindings(groups, ignored):
    """Which calibration groups each explicit Master actually calibrates."""
    explicit = {g["id"]: g["explicit_role"] for g in groups if g.get("explicit_role")}
    bound = {role: [] for role in explicit.values()}
    for group in groups:
        for gid in (group.get("calibration") or {}).values():
            if gid in explicit:
                bound[explicit[gid]].append(group["id"])
    return {"bound": {role: ids for role, ids in bound.items() if ids},
            "unused": {**{role: "imported but no calibration group uses it" for role, ids in bound.items() if not ids}, **ignored}}


def replaced_raw_types(masters, raw_types):
    """Raw calibration group types that explicit Masters replace.

    Raw Darks are kept while a group without an explicit dark binding may still
    need them: the Light without `dark`, or raw Flats without `dark_flat`.
    """
    replaced = {MASTER_ROLES[role] for role in masters if role in ("bias", "flat")}
    if "dark" in masters or "dark_flat" in masters:
        light_needs = "dark" not in masters
        flats_in_job = "flat" not in masters and "flat" in raw_types
        flat_needs = flats_in_job and "dark_flat" not in masters
        if not light_needs and not flat_needs:
            replaced.add("dark")
    return replaced


def prepare_masters(processing, light, groups, *, hash_inputs=False):
    """Explicit role bindings override automatic matching, never date selection."""
    result = []
    for role, supplied in processing.get("master_inputs", {}).items():
        entry = deepcopy(supplied); path = Path(entry["path"])
        spec = image_spec(path, entry.get("image_index", 0))
        if spec["shape"] != light["shape"]:
            fail("Explicit Master geometry differs from its Light group")
        if hash_inputs:
            actual = digest(path)
            if entry.get("sha256", actual).lower() != actual:
                fail("Explicit Master checksum mismatch")
            entry['sha256'] = actual
        entry.update(spec=spec, source_dtype=spec["dtype"], native_slot_dtype="float32")
        kind = MASTER_ROLES[role]
        template = next((g for g in groups if g["group_type"] == kind), light)
        group = deepcopy(template)
        group.update(id="EXPLICIT_MASTER_" + role.upper(), group_type=kind, explicit_role=role,
            image_type={"bias": 1, "dark": 2, "flat": 3}[kind], frame_ids=[], source_frames=[],
            has_master=True, external_master=entry, calibration_required=False,
            calibration={"master_bias": None, "master_dark": None, "master_flat": None})
        group["exposure_s"] = entry.get("exposure_s", 0.)
        result.append(group)
    return result


def publish_manifest(prepared, result, output):
    """Publish only after all required array writes have drained successfully."""
    from glass.api import _atomic_json
    from glass.wbpp_independent import _json_value
    from glass.wbpp_frame_isolation import calibration_census
    output = Path(output)
    registration = result.pop("_registration_continuation", None)
    if registration is not None:
        from glass.wbpp_registration_handoff import publish_registered
        publish_registered(prepared, result, output, registration)
    if prepared["request"].get("processing", {}).get("mode") != "calibrate_only":
        return
    by_id = {f["id"]: f for f in prepared["manifest"]["frames"]}
    expected_ids = prepared["light_groups"][0]["frame_ids"]
    if list(result["frames"]) != list(expected_ids):
        fail("Calibration result must retain its complete ordered input census")
    census = calibration_census(expected_ids, result.get("frame_exclusions", []))
    exclusions = {row["source_id"]: row for row in census["frame_exclusions"]}
    hash_arrays = prepared["request"].get("options", {}).get("hash_inputs", False)
    frames = []
    for order, (sid, path) in enumerate(result["frames"].items()):
        source = by_id[sid]; path = Path(path)
        spec = image_spec(path)
        ic = output / "calibrated" / (sid + "_ic_measurement.json")
        frames.append({"source_id": sid, "order": order, "image": {"path": path.relative_to(output).as_posix(),
            "sha256": digest(path) if hash_arrays else None, **spec}, "exposure_s": source["exposure_s"], "source": source,
            "calibration": result["calibration_audits"][sid],
            "ic": {"path": ic.relative_to(output).as_posix(), "sha256": digest(ic)} if sid not in exclusions and ic.exists() else None})
        if sid in exclusions:
            frames[-1]["exclusion"] = exclusions[sid]
    document = {"schema": STAGE_SCHEMA, "state": "succeeded", "boundary": "after_calibration_before_lps_cc_ss",
        "identity": prepared["request"]["processing"]["identity"], "frames": frames,
        "units": "normalized_linear", "row_order": "top_down", "parameters": prepared["request"]["wbpp_parameters"],
        "pre_group_parameters": prepared["light_groups"][0]["parameters"],
        "post_group_parameters": prepared["post_groups"][0]["parameters"],
        "masters": deepcopy(result["masters"]), "master_bindings": deepcopy(prepared.get("master_bindings")),
        "retention": "explicit_release_after_all_consumers",
        "actual_field_verified": False,
        "sample_domain": "process_float32_unmodified", **census}
    if "cfa_color" in prepared:
        document["cfa_pattern"] = prepared["cfa_color"]["pattern"]
    for master in document["masters"].values():
        for role in ("pixels", "coverage", "rejection_low", "rejection_high"):
            artifact = master.get(role)
            if artifact and Path(artifact["path"]).is_relative_to(output):
                artifact["path"] = Path(artifact["path"]).relative_to(output).as_posix()
    path = output / "stage_manifest.json"; _atomic_json(path, _json_value(document))
    result["stage_manifest"] = {"path": str(path), "sha256": digest(path), "schema": STAGE_SCHEMA}


def load_producers(processing, output, hash_inputs=False):
    from glass.cpu.debayer import BAYER_PATTERNS
    from glass.wbpp_frame_isolation import validate_calibration_census
    rows, dependencies, seen, seen_paths = [], [], set(), set()
    for entry in processing["producer_manifests"]:
        path = Path(entry["path"])
        if Path(output).resolve().is_relative_to(path.parent) or path.parent.is_relative_to(Path(output).resolve()):
            fail("Consumer output must be disjoint from producer artifacts")
        if digest(path) != entry["sha256"].lower():
            fail("Producer manifest checksum mismatch")
        document = json.loads(path.read_text(encoding="utf-8-sig"))
        if document.get("schema") != STAGE_SCHEMA or document.get("state") != "succeeded" or document.get("boundary") != "after_calibration_before_lps_cc_ss":
            fail("Producer is not a completed calibration boundary")
        if document.get("identity") != processing["identity"]:
            fail("Cannot combine different targets, fields or channels")
        tile = document.get("cfa_pattern")
        cfa = processing.get("cfa")
        if (tile is None) != (cfa is None) or (tile is not None and tile not in BAYER_PATTERNS):
            fail("The consumer CFA mode must match the typed calibration producer")
        if cfa and cfa["pattern"] not in ("auto", tile):
            fail("Consumer Bayer pattern differs from the effective producer phase")
        census = validate_calibration_census(document)
        for expected_order, row in enumerate(document["frames"]):
            row = deepcopy(row); sid = row["source_id"]
            if not safe_source_id(sid) or row.get("order") != expected_order or sid in seen:
                fail("Producer order is malformed or a source ID occurs more than once")
            exposure = row.get("exposure_s")
            if (type(exposure) not in (int, float) or not math.isfinite(exposure) or exposure <= 0
                    or row["source"].get("id") != sid or row["source"].get("exposure_s") != exposure):
                fail("Producer source identity or actual exposure is malformed")
            seen.add(sid)
            for key in ("image", "ic"):
                artifact = row.get(key)
                if artifact is None:
                    continue
                source = (path.parent / artifact["path"]).resolve()
                if not source.is_relative_to(path.parent) or not source.is_file():
                    fail("Missing, escaping or changed producer artifact")
                if (hash_inputs or key == "ic") and digest(source) != artifact["sha256"]:
                    fail("Missing, escaping or changed producer artifact")
                artifact["path"] = str(source)
            image_path = row["image"]["path"]
            if image_path.casefold() in seen_paths:
                fail("Same calibrated image occurs more than once")
            seen_paths.add(image_path.casefold())
            spec = image_spec(image_path)
            if spec["shape"] != row["image"]["shape"] or np.dtype(spec["dtype"]) != np.dtype(row["image"]["dtype"]) or np.dtype(spec["dtype"]) != np.dtype(np.float32):
                fail("Producer image must retain the native Float32 intermediate")
            row["ic_document"] = json.loads(Path(row["ic"]["path"]).read_text(encoding="utf-8-sig")) if row.get("ic") else None
            if row["ic_document"] is not None:
                from glass.engine.wbpp_measurement_gpu import _independent_ic_metadata
                _independent_ic_metadata(row["ic_document"], sid)
            row["producer_manifest"] = str(path); row["producer_parameters"] = document["parameters"]
            row["pre_group_parameters"] = document["pre_group_parameters"]
            row["post_group_parameters"] = document["post_group_parameters"]
            if tile is not None:
                row["cfa_pattern"] = tile
            rows.append(row)
        dependencies.append({**entry, "role": "calibrated_producer", "frames": len(document["frames"]),
            "usable_frames": census["counts"]["usable"], "excluded_frames": census["counts"]["excluded"],
            "input_source_ids": census["input_source_ids"], "frame_exclusions": census["frame_exclusions"],
            "frame_exposures_s": {row["source_id"]: row["exposure_s"] for row in document["frames"]}})
    if not rows:
        fail("No calibrated frames supplied")
    if processing.get("frames"):
        order = processing["frames"]
        if len(order) != len(rows) or set(order) != seen:
            fail("Post processing.frames must cover every producer source ID exactly once")
        by_id = {row["source_id"]: row for row in rows}
        rows = [by_id[sid] for sid in order]
    # Validate every original source and its artifact before applying exclusions.
    # An all-excluded producer is valid when other producers supply usable frames.
    rows = [row for row in rows if row.get("exclusion") is None]
    if not rows:
        fail("No usable calibrated frames remain after scientific exclusions", "insufficient_frames")
    return rows, dependencies


def prepare_post_inputs(request):
    from glass.wbpp_independent_contract import (
        PROFILE, _check_cfa_references, _master_config, _execution_plan, _resolve_decisions,
        _post_reference_bindings, _resolve_templates,
    )
    from glass.wbpp_group_parameters import resolve_group_overrides
    rows, dependencies = load_producers(request["processing"], request["output_dir"],
                                        request.get("options", {}).get("hash_inputs", False))
    output = Path(request["output_dir"])
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        fail("Consumer output must be absent or empty", "output_exists")
    shapes = {tuple(row["image"]["shape"]) for row in rows}
    bins = {(row["source"].get("binning_x"), row["source"].get("binning_y")) for row in rows}
    filters = {row["source"].get("filter") for row in rows}
    allowed = request["processing"].get("allowed_original_filters")
    if allowed is not None:
        filter_ok = filters.issubset(set(allowed))
    else:
        filter_ok = len(filters) == 1
    canonical = CHANNEL_ALIASES.get(request["processing"]["identity"]["channel"].strip().casefold())
    if canonical is not None and any(not isinstance(f, str) or CHANNEL_ALIASES.get(f.strip().casefold()) != canonical for f in filters):
        filter_ok = False
    if len(shapes) != 1 or len(bins) != 1 or not filter_ok:
        fail("Joint integration requires compatible geometry, binning and channel")
    tiles = {row.get("cfa_pattern") for row in rows}
    if len(tiles) != 1:
        fail("Calibrated CFA inputs require one common Bayer phase")
    tile = tiles.pop()
    color = {"pattern": tile, "output": request["processing"]["cfa"]["output"]} if tile is not None else None
    if not 1 <= len(rows) <= 4096:
        fail("Joint processing accepts 1..4096 calibrated frames")
    shape = list(next(iter(shapes))); p = request["wbpp_parameters"]
    control = deepcopy(rows[0]["pre_group_parameters"])
    # LPS/CC belong to the shared continuation, not to separate calibration batches.
    for row in rows:
        if row["producer_parameters"]["linearPatternSubtraction"] != p["linearPatternSubtraction"]:
            fail("Consumer LPS setting differs from the declared producer continuation")
        for key, value in control.items():
            if key.startswith("ccData.") and row["pre_group_parameters"].get(key) != value:
                fail("Producer batches disagree on shared CosmeticCorrection controls")
    frames = []
    for row in rows:
        frame = deepcopy(row["source"])
        frame.update(id=row["source_id"], original_source_path=frame.get("path"),
                     path=row["image"]["path"], file_format="npy", checksum_optional=row["image"]["sha256"],
                     staged_image=row["image"], staged_calibration=row["calibration"], staged_ic=row["ic_document"])
        frames.append(frame)
    ids = [r["source_id"] for r in rows]
    exposures = [r["exposure_s"] for r in rows]
    group = dict(id="STAGED_LIGHT", mode=1, image_type=4, group_type="light", filter=canonical or next(iter(filters)) or "",
        binning=next(iter(bins))[0], size=dict(width=shape[1], height=shape[0]), shape=shape, output_shape=shape,
        exposure_s=exposures[0] if len(set(exposures)) == 1 else None, frame_ids=ids,
        source_frames=[dict(id=f["id"], source_path=f["path"]) for f in frames], has_master=False,
        is_cfa=color is not None, warnings=[], parameters=control, keywords={}, calibration_required=False,
        calibration=dict(master_bias=None, master_dark=None, master_flat=None),
        mixed_exposures_s=[r["exposure_s"] for r in rows])
    post = {**deepcopy(group), "id": "STAGED_LIGHT:POST", "mode": 2,
            "source_pre_group_ids": [group["id"]], "parameters": deepcopy(rows[0]["post_group_parameters"])}
    applied = resolve_group_overrides(request["group_overrides"], [group, post], target="independent")
    for binding in applied:
        (group if binding["group_id"] == group["id"] else post)["parameters"].update(binding["parameters"])
    if color and (post["parameters"]["fastIntegrationData.enabled"] or post["parameters"]["drizzleData.enabled"]):
        fail("CFA processing currently uses ordinary integration, without FI or Drizzle", "unsupported_parameter")
    if post["parameters"]["fastIntegrationData.enabled"] and p["integrate"]:
        fail("Active FastIntegration is unavailable after calibration", "unsupported_store_stage")
    stop = request["processing"].get("stop_after")
    group["master_config"] = _master_config(group, {**p, "integrate": False} if stop else p,
                                            fast_enabled=post["parameters"]["fastIntegrationData.enabled"])
    if p["localNormalization"]:
        from glass.engine.wbpp_ln_estimator import effective_scale
        scale = min(shape) / p["localNormalizationGridSize"]
        if not 32 <= scale <= 8192 or min(shape) < max(256, 2 * effective_scale(scale)) or math.prod(shape) > 2**31-1:
            fail("Unsupported LocalNormalization geometry")
    if p["linearPatternSubtraction"] and (len(rows) < 3 or min(shape) <= 257):
        fail("LPS continuation needs at least three frames and dimensions greater than257")
    request["decisions"] = _post_reference_bindings(request["decisions"], [post])
    from types import SimpleNamespace
    reference_paths, ambiguous = reference_path_aliases(
        (f[key], f["id"]) for f in frames for key in ("path", "original_source_path"))
    external = _resolve_decisions(request["decisions"], [group, post], [SimpleNamespace(**f) for f in frames],
                                  bound_paths=reference_paths, ambiguous_paths=ambiguous)
    if color:
        _check_cfa_references(external)
    external.extend(_resolve_templates(request["process_templates"], [group]))
    external.extend(dict(path=d["path"], role="producer_manifest", expected_sha256=d["sha256"]) for d in dependencies)
    plan = _execution_plan(p, [group], [group], request["decisions"], [post], stop_after=stop)
    apply_stop_after(plan, stop)
    plan["reference_path_source_ids"] = reference_paths
    plan["stages"]["calibration"] = False
    if color:
        plan["stages"]["debayer"] = True
    return dict(profile=PROFILE, request=request, manifest=dict(schema_version=1, root=request["input_root"], frames=frames),
        groups=[group], light_groups=[group], post_groups=[post], calibration_jobs=[],
        resolved_group_overrides=applied, requested_decisions=deepcopy(request["decisions"]), execution_plan=plan,
        external_inputs=external, stage_dependencies=dependencies,
        producer_input_source_ids=list(request["processing"].get("frames") or [sid for dep in dependencies for sid in dep["input_source_ids"]]),
        producer_usable_source_ids=ids,
        producer_frame_exposures_s={sid: exposure for dep in dependencies for sid, exposure in dep["frame_exposures_s"].items()},
        producer_frame_exclusions=[row for dep in dependencies for row in dep.get("frame_exclusions", [])],
        input_sample_encoding=dict(dtype="float32", normalization_divisor=None, fits_coordinate_convention="top-down"),
        runtime_dependencies=dict(pixinsight=False), actual_field_verified=False,
        **({"cfa_color": color} if color else {}),
        input_order_source="explicit_processing_frames" if request["processing"].get("frames") else "producer_then_manifest_order",
        limitations=["explicit compatible single-channel frame-level joint integration; declared field identity is not measured field verification"])
