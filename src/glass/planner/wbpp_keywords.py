"""Grouping keyword values for independent PRE and POST plans."""
from __future__ import annotations

from pathlib import Path
import re


def parse_grouping_keywords(value: str) -> dict[str, str]:
    """Parse ordered NAME [pre|post|prepost] entries separated by semicolons."""
    modes = {}
    for entry in value.split(";"):
        fields = entry.split()
        if not fields:
            continue
        name = fields[0].upper()
        mode = fields[1].lower() if len(fields) == 2 else "pre"
        if (len(fields) > 2 or mode not in ("pre", "post", "prepost")
                or re.fullmatch(r"[A-Z0-9][A-Z0-9_]*", name) is None or name in modes):
            raise ValueError(f"Invalid or repeated grouping keyword: {entry.strip()}")
        modes[name] = mode
    return modes


def grouping_keyword_values(frames, modes):
    """Use the last delimited keyword in each original file path."""
    patterns = {name: re.compile(rf"(?<![A-Za-z0-9]){re.escape(name)}[-_ ]([A-Za-z0-9 .():-]+)",
                                 re.IGNORECASE) for name in modes}
    values = {"pre": {}, "post": {}}
    for frame in frames:
        path = str(Path(frame.path).with_suffix(""))
        fields = {}
        for name, pattern in patterns.items():
            match = None
            for match in pattern.finditer(path):
                pass
            if match is not None:
                fields[name] = match.group(1)
        for phase, rows in values.items():
            if fields:
                rows[frame.id] = {name: value for name, value in fields.items() if phase in modes[name]}
    return values["pre"], values["post"]
