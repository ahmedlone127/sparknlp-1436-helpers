"""Resolve every model call in the inventory to the exact variant spark-nlp would download.

The real Scala/Python pretrained() code builds each request. A RecordingDownloader
(tools/recorder) sits in place of Spark NLP's downloaders, pins libVersion/sparkVersion,
writes what resolveLink picks to resolutions.jsonl, and refuses to download.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import sys
from dataclasses import asdict, dataclass

REPO = "/Users/mac/work/sparknlp-1436"
LIB_VERSION = "7.0.1"
SPARK_VERSION = "3.5.0"
LOCAL_APIS = ("loadSavedModel", "training")


@dataclass(frozen=True)
class Call:
    language: str
    api: str
    annotator: str
    fqcn: str
    args: tuple
    kwargs: tuple


def call_from_record(language: str, model_call: dict) -> Call | None:
    if model_call["api"] in LOCAL_APIS or model_call["unresolved_args"]:
        return None
    return Call(
        language=language,
        api=model_call["api"],
        annotator=model_call["annotator"],
        fqcn=model_call["fqcn"] if language == "scala" else "",
        args=tuple(model_call["args"]),
        kwargs=tuple(sorted(model_call["kwargs"].items())),
    )


def call_id(c: Call) -> str:
    return hashlib.sha1(json.dumps(asdict(c), sort_keys=True).encode()).hexdigest()


def distinct_calls(records: list[dict]) -> list[Call]:
    seen: dict[str, Call] = {}
    for r in records:
        if r["skipped"]:
            continue
        for mc in r["model_calls"]:
            c = call_from_record(r["language"], mc)
            if c is not None:
                seen.setdefault(call_id(c), c)
    return list(seen.values())


def pending_calls(calls: list[Call], done: set[str]) -> list[Call]:
    return [c for c in calls if call_id(c) not in done]


def pick_resolutions(lines: list[dict]) -> dict[str, dict]:
    """Per call: the first download that resolved (where the real code stops), else the first
    size check that resolved, else the last record (for its request and error)."""
    records: dict[str, list[dict]] = {}
    for rec in lines:
        records.setdefault(rec["call_id"], []).append(rec)

    def pick(recs: list[dict]) -> dict:
        for phase in ("download", "size"):
            hit = next((r for r in recs if r["phase"] == phase and r.get("resolved")), None)
            if hit:
                return hit
        return recs[-1]

    return {cid: pick(recs) for cid, recs in records.items()}


def load_resolutions(path: str) -> dict[str, dict]:
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return pick_resolutions([json.loads(l) for l in f if l.strip()])


def start_session(assembly_jar: str | None, recorder_jar: str, classpath: str | None = None):
    """With `classpath` (sbt's Runtime/fullClasspath) the JVM loads the compiled classes the way
    the branch's tests do. The shaded assembly jar loses the nested-class metadata of the
    com.johnsnowlabs.nlp.annotator alias objects, so library code that calls them (e.g.
    ZeroShotNerModel.pretrained) only behaves like the tests on this classpath."""
    sys.path.insert(0, os.path.join(REPO, "python"))
    from pyspark.sql import SparkSession

    builder = SparkSession.builder.master("local[1]")
    if classpath:
        builder = builder.config("spark.driver.extraClassPath", f"{classpath}:{recorder_jar}")
    else:
        builder = builder.config("spark.jars", f"{assembly_jar},{recorder_jar}")
    return builder.config("spark.driver.memory", "4G").config("spark.ui.enabled", "false").getOrCreate()


def _scala_module(spark, fqcn: str):
    jvm = spark._jvm
    loader = jvm.java.lang.Thread.currentThread().getContextClassLoader()
    cls = jvm.java.lang.Class.forName(fqcn + "$", True, loader)
    return cls.getField("MODULE$").get(None)


def _python_class(name: str):
    import sparknlp.annotator
    import sparknlp.base

    for mod in (sparknlp.annotator, sparknlp.base):
        if hasattr(mod, name):
            return getattr(mod, name)
    raise LookupError(f"no Python class {name} in sparknlp.annotator or sparknlp.base")


def python_method(c: Call) -> str:
    """Tests choose an engine with HasEngine.pretrainedEngine(name, lang, engine=...)."""
    return "pretrainedEngine" if "engine" in dict(c.kwargs) else "pretrained"


def call_model(c: Call, spark):
    """Run the call the way the test does and return what it returns."""
    kwargs = dict(c.kwargs)
    if c.language == "python" and c.api == "pretrained":
        return getattr(_python_class(c.annotator), python_method(c))(*c.args, **kwargs)
    if c.language == "python" and c.api == "pretrained_pipeline":
        from sparknlp.pretrained import PretrainedPipeline

        return PretrainedPipeline(*c.args, **kwargs)
    if c.language == "scala" and c.api == "pretrained":
        return _scala_module(spark, c.fqcn).pretrained(*c.args)
    if c.language == "scala" and c.api == "pretrained_pipeline":
        name = c.args[0]
        lang = c.args[1] if len(c.args) > 1 else "en"
        remote = c.args[2] if len(c.args) > 2 else None
        return spark._jvm.com.johnsnowlabs.nlp.pretrained.PythonResourceDownloader.downloadPipeline(name, lang, remote)
    raise ValueError(f"unsupported call {c.language}/{c.api}")


def invoke(c: Call, spark) -> str:
    """Run the call with the recorder installed. Every real call ends without a download."""
    try:
        out = call_model(c, spark)
    except Exception as e:  # noqa: BLE001 - every outcome is recorded, none may stop the run
        msg = str(e)
        if "recorder: no downloads" in msg or "Was not found appropriate resource" in msg:
            return "aborted"
        if "Can not find" in msg:
            return "not_found"
        first = msg.splitlines()[0][:300] if msg else type(e).__name__
        return "error: " + first
    return "not_found" if out is None else "error: call returned a model (recorder not installed?)"


def _done_ids(calls_path: str) -> set[str]:
    """Call ids whose latest outcome is final; harness errors ("error: ...") are retried."""
    if not os.path.exists(calls_path):
        return set()
    latest: dict[str, str] = {}
    with open(calls_path) as f:
        for l in f:
            if l.strip():
                d = json.loads(l)
                latest[d["call_id"]] = d["outcome"]
    return {cid for cid, outcome in latest.items() if not outcome.startswith("error")}


def main(argv: list[str]) -> int:
    if len(argv) not in (4, 5):
        print("usage: python3 -m resolve.resolve_calls <records.json> <out_dir> <assembly_jar> <recorder_jar> [lib_version]", file=sys.stderr)
        return 2
    records_path, out_dir, assembly_jar, recorder_jar = argv[:4]
    lib_version = argv[4] if len(argv) == 5 else LIB_VERSION
    classpath = None
    if assembly_jar.startswith("--classpath="):
        with open(assembly_jar[len("--classpath="):]) as f:
            classpath, assembly_jar = f.read().strip(), None
    with open(records_path) as f:
        records = json.load(f)
    calls_path = os.path.join(out_dir, "calls.jsonl")
    resolutions_path = os.path.join(out_dir, "resolutions.jsonl")
    todo = pending_calls(distinct_calls(records), _done_ids(calls_path))
    print(f"{len(todo)} calls to resolve")
    if not todo:
        return 0

    spark = start_session(assembly_jar, recorder_jar, classpath=classpath)
    bridge = spark._jvm.taxonomy.RecorderBridge
    bridge.install(os.path.abspath(resolutions_path), lib_version, SPARK_VERSION)
    try:
        with open(calls_path, "a") as out:
            for i, c in enumerate(todo, 1):
                cid = call_id(c)
                bridge.setCallId(cid)
                outcome = invoke(c, spark)
                out.write(json.dumps({"call_id": cid, "call": asdict(c), "outcome": outcome}) + "\n")
                out.flush()
                print(f"[{i}/{len(todo)}] {c.language} {c.annotator} {list(c.args)} {dict(c.kwargs)} -> {outcome}", flush=True)
    finally:
        bridge.close()
        spark.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
