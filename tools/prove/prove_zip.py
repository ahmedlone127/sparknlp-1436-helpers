"""Collect engine evidence from a saved Spark NLP model or pipeline zip."""
from __future__ import annotations

import json
import zipfile
from dataclasses import dataclass, field

from prove.engine_files import engine_file_names, sniff_engine

_STAGES = "stages/"
_META = "metadata/part-00000"
_SNIFF_BYTES = 4096  # enough to look inside an engine file wrapped in its own zip


@dataclass
class StageProof:
    dir: str
    cls: str
    engine_param: str | None
    has_engine_default: bool
    engine_files: list[str] = field(default_factory=list)
    sniffed: dict[str, str] = field(default_factory=dict)


@dataclass
class ZipProof:
    key: str
    size_mb: float
    root: StageProof
    stages: list[StageProof] = field(default_factory=list)


def _sniff_unnamed(zf: zipfile.ZipFile, prefix: str, names: list[str]) -> dict[str, str]:
    """First-bytes check of top-level files when no file name identifies an engine."""
    found = {}
    for n in names:
        if "/" in n or n.startswith("."):
            continue
        with zf.open(prefix + n) as f:
            engine = sniff_engine(f.read(_SNIFF_BYTES))
        if engine:
            found[n] = engine
    return found


def _stage_proof(zf: zipfile.ZipFile, dir_name: str, names: list[str]) -> StageProof:
    cls, engine_param, has_default = "", None, False
    prefix = f"{_STAGES}{dir_name}/" if dir_name else ""
    if _META in names:
        first = zf.read(prefix + _META).decode("utf-8", "replace").splitlines()[0]
        meta = json.loads(first)
        cls = meta.get("class", "").rsplit(".", 1)[-1]
        engine_param = (meta.get("paramMap") or {}).get("engine")
        has_default = "engine" in (meta.get("defaultParamMap") or {})
    files = engine_file_names(names)
    sniffed = {} if files else _sniff_unnamed(zf, prefix, names)
    return StageProof(dir_name, cls, engine_param, has_default, files, sniffed)


def prove(zf: zipfile.ZipFile, key: str, size_bytes: int) -> ZipProof:
    root_names: list[str] = []
    stage_names: dict[str, list[str]] = {}
    for n in zf.namelist():
        if n.endswith("/"):
            continue
        if n.startswith(_STAGES) and n.count("/") >= 2:
            d, rest = n[len(_STAGES):].split("/", 1)
            stage_names.setdefault(d, []).append(rest)
        else:
            root_names.append(n)
    root = _stage_proof(zf, "", root_names)
    stages = [_stage_proof(zf, d, names) for d, names in sorted(stage_names.items())]
    return ZipProof(key, round(size_bytes / 1e6, 1), root, stages)
