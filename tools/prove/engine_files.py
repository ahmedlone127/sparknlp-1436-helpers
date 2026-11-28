"""Recognise engine files inside a saved Spark NLP model.

Spark NLP writes engine files without the usual extensions: albert_onnx, albert_onnx_data,
bert_tensorflow, albert_openvino. GGUF files keep .gguf. Every name Spark NLP passes to
writeOpenvinoModels ends in .xml, with the weights inside that one file. Standard names
(.onnx, saved_model.pb, an OpenVINO .xml/.bin pair) are recognised too. Files whose names say
nothing (older uploads used encoder_model, decoder_model) are identified by their first bytes.
"""
from __future__ import annotations

import posixpath
import re
import struct
import zlib

# The engine word as a whole "_"-separated token: albert_onnx, albert_onnx_data, onnx_model,
# bert_tensorflow, tensorflow_lm, albert_openvino.
_ONNX = re.compile(r"(^|_)onnx(_|$)")
_TF = re.compile(r"(^|_)tensorflow(_|$)")
_OPENVINO = re.compile(r"(^|_)openvino(_|$)")
_IGNORED_DIRS = {"metadata", "fields"}


def engine_from_filename(name: str) -> str | None:
    parts = name.strip("/").split("/")
    if any(p in _IGNORED_DIRS for p in parts[:-1]):
        return None
    base = parts[-1]
    if not base or base.startswith("."):
        return None
    if _ONNX.search(base) or base.endswith(".onnx"):
        return "onnx"
    if _TF.search(base) or base == "saved_model.pb":
        return "tensorflow"
    if _OPENVINO.search(base) or base.endswith(".xml"):
        return "openvino"
    if base.endswith(".gguf"):
        return "gguf"
    return None


# ONNX files are a protobuf ModelProto: field 1 ir_version (tag 0x08, small varint), then a
# length-delimited field (producer_name, opset_import, graph...).
_ONNX_SECOND_TAGS = {0x12, 0x1A, 0x22, 0x2A, 0x3A, 0x42}


def _unwrap_zip(head: bytes) -> bytes | None:
    """First bytes of the first entry of a zip that starts at `head` (stored or deflated)."""
    if len(head) < 30:
        return None
    method, = struct.unpack("<H", head[8:10])
    name_len, extra_len = struct.unpack("<HH", head[26:30])
    data = head[30 + name_len + extra_len:]
    if method == 0:
        return data[:64]
    if method == 8:
        try:
            return zlib.decompressobj(-15).decompress(data, 64)
        except zlib.error:
            return None
    return None


def sniff_engine(head: bytes, _depth: int = 0) -> str | None:
    if head.startswith(b"PK\x03\x04") and _depth == 0:
        inner = _unwrap_zip(head)
        return sniff_engine(inner, 1) if inner else None
    if head.startswith(b"GGUF"):
        return "gguf"
    if head.lstrip().startswith(b"<?xml") or head.lstrip().startswith(b"<net"):
        return "openvino"
    if len(head) >= 3 and head[0] == 0x08 and head[1] < 0x80 and head[2] in _ONNX_SECOND_TAGS:
        return "onnx"
    return None


def _openvino_pair_files(names: list[str]) -> set[str]:
    usable = [n for n in names if not posixpath.basename(n).startswith(".")]
    stems = {posixpath.splitext(n)[0] for n in usable if n.endswith(".xml")}
    return {n for n in usable if posixpath.splitext(n)[0] in stems and n.endswith((".xml", ".bin"))
            and posixpath.splitext(n)[0] + ".bin" in usable}


def engine_file_names(names: list[str]) -> list[str]:
    pair = _openvino_pair_files(names)
    return sorted(n for n in names if engine_from_filename(n) is not None or n in pair)


def dir_engines(names: list[str]) -> set[str]:
    engines = {e for e in (engine_from_filename(n) for n in names) if e}
    if _openvino_pair_files(names):
        engines.add("openvino")
    return engines
