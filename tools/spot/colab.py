"""Runs on Colab, against the pip-installed spark-nlp release on pyspark 3.5.0.

Part A puts the recorder in front of the real release's downloader and replays every call.
Part B runs each planned call for real: per batch a fresh JVM, an empty cache folder and its own
temp folder, all deleted afterwards. Both write JSON lines and pick up where they stopped after a
crash; a call that was running when the runtime died is recorded, not retried.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from dataclasses import asdict

from prove.prove_zip import prove
from resolve.resolve_calls import Call, call_model, invoke


def call_from_entry(entry: dict) -> Call:
    c = entry["call"]
    return Call(c["language"], c["api"], c["annotator"], c["fqcn"], tuple(c["args"]),
                tuple(tuple(kv) for kv in c["kwargs"]))


def _events(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    out = []
    with open(path) as f:
        for line in f:
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(d, dict) and "call_id" in d:
                out.append(d)
    return out


def done_ids(path: str) -> set[str]:
    return {d["call_id"] for d in _events(path) if d.get("event") != "start"}


def started_ids(path: str) -> set[str]:
    return {d["call_id"] for d in _events(path) if d.get("event") == "start"}


def _unretried_errors(path: str) -> tuple[set[str], dict[str, dict]]:
    events = _events(path)
    latest = {d["call_id"]: d for d in events if d.get("event") == "result"}
    last = {d["call_id"]: d for d in events}
    return {cid for cid, d in latest.items() if d.get("error") and not d.get("retry")}, last


def retry_ids(path: str) -> set[str]:
    """Calls whose latest result is an error that has not been retried on its own yet."""
    errors, last = _unretried_errors(path)
    return {cid for cid in errors if last[cid].get("event") != "start"}


def died_in_retry_ids(path: str) -> set[str]:
    """Calls whose retry started but never finished: the runtime died during it."""
    errors, last = _unretried_errors(path)
    return {cid for cid in errors if last[cid].get("event") == "start"}


def new_model_folders(before: set[str], after: set[str]) -> list[str]:
    return sorted(n for n in after - before if not n.startswith(".") and not n.endswith(".zip"))


class DirArchive:
    """The zipfile.ZipFile calls prove() makes, over an unzipped model folder."""

    def __init__(self, root: str):
        self.root = root

    def namelist(self) -> list[str]:
        names = []
        for d, dirs, files in os.walk(self.root):
            dirs.sort()
            rel = os.path.relpath(d, self.root).replace(os.sep, "/")
            names += [f if rel == "." else f"{rel}/{f}" for f in sorted(files)]
        return names

    def open(self, name: str):
        return open(os.path.join(self.root, name), "rb")

    def read(self, name: str) -> bytes:
        with self.open(name) as f:
            return f.read()


def reported_engines(out, java_types: tuple | None = None) -> list | None:
    """[[class, getEngine() or None]] for the loaded model, or for each stage of a pipeline."""
    if out is None:
        return None
    if java_types is None:
        from py4j.java_gateway import JavaObject

        java_types = (JavaObject,)
    if isinstance(out, java_types):
        stages = list(out.stages()) if out.getClass().getSimpleName() == "PipelineModel" else [out]
    elif hasattr(out, "model") and hasattr(out.model, "stages"):
        stages = [s._java_obj for s in out.model.stages]
    else:
        stages = [out._java_obj]
    found = []
    for j in stages:
        try:
            engine = j.getEngine()
        except Exception:  # noqa: BLE001 - classes without an engine param
            engine = None
        found.append([j.getClass().getSimpleName(), engine])
    return found


# ---- Colab only below: needs a JVM ----

def _forget_spark_files() -> None:
    """pyspark puts the jars Spark downloads on sys.path, inside Spark's userFiles folder, which Spark
    deletes when it stops. A deleted archive left there makes pkgutil.iter_modules() raise KeyError."""
    for path in [p for p in sys.path if f"{os.sep}userFiles-" in p]:
        sys.path.remove(path)
        sys.path_importer_cache.pop(path, None)


def stop_jvm() -> None:
    """Stop Spark and end its JVM so the next start gets a new one with new settings."""
    from pyspark import SparkContext
    from pyspark.sql import SparkSession

    try:
        for stop in (lambda: SparkSession._instantiatedSession.stop(), lambda: SparkContext._active_spark_context.stop()):
            try:
                stop()
            except Exception:  # noqa: BLE001 - nothing running, or the JVM is already gone
                pass
        gateway = SparkContext._gateway
        if gateway is not None:
            try:
                gateway.shutdown()
            except Exception:  # noqa: BLE001
                pass
            proc = getattr(gateway, "proc", None)
            if proc is not None:
                try:
                    proc.stdin.close()  # pyspark's JVM exits when its stdin closes
                    proc.wait(timeout=60)
                except Exception:  # noqa: BLE001
                    proc.kill()
                    proc.wait()
        SparkContext._gateway = SparkContext._jvm = SparkContext._active_spark_context = None
        SparkSession._instantiatedSession = SparkSession._activeSession = None
    finally:
        _forget_spark_files()


def start_jvm(cache_dir: str, tmp_dir: str, memory: str, jars: str | None = None):
    import sparknlp

    os.makedirs(cache_dir, exist_ok=True)
    os.makedirs(tmp_dir, exist_ok=True)
    params = {"spark.driver.extraJavaOptions": f"-Djava.io.tmpdir={tmp_dir}", "spark.local.dir": tmp_dir,
              "spark.ui.enabled": "false"}
    if jars:
        params["spark.jars"] = jars
    return sparknlp.start(memory=memory, cache_folder=cache_dir, params=params)


def _alive(spark) -> bool:
    try:
        spark._jvm.java.lang.System.currentTimeMillis()
        return True
    except Exception:  # noqa: BLE001
        return False


def _append(path: str, record: dict) -> None:
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


def _error(e: BaseException) -> str:
    """One line; for a Py4JJavaError the Java exception, not py4j's "An error occurred while calling"."""
    msg = str(e).strip()
    try:
        msg = str(e.java_exception.toString())
    except Exception:  # noqa: BLE001 - not a Java error, or the JVM is gone
        pass
    return f"{type(e).__name__}: {msg.splitlines()[0][:1000] if msg else ''}"


def run_part_a(entries: list[dict], out_dir: str, recorder_jar: str, memory: str = "6G") -> None:
    calls_path = os.path.join(out_dir, "part_a_calls.jsonl")
    res_path = os.path.join(out_dir, "part_a_resolutions.jsonl")
    todo = [e for e in entries if e["call_id"] not in done_ids(calls_path)]
    print(f"Part A: {len(todo)} of {len(entries)} calls to replay", flush=True)
    if not todo:
        return
    import sparknlp

    work = os.path.join(out_dir, "part_a_work")
    spark = start_jvm(os.path.join(work, "cache"), os.path.join(work, "tmp"), memory, jars=recorder_jar)
    print("spark-nlp", sparknlp.version(), "| spark", spark.version, flush=True)
    bridge = spark._jvm.taxonomy.RecorderBridge
    bridge.install(res_path, sparknlp.version(), spark.version)  # the installed versions: pinning changes nothing
    try:
        for i, e in enumerate(todo, 1):
            bridge.setCallId(e["call_id"])
            outcome = invoke(call_from_entry(e), spark)
            _append(calls_path, {"call_id": e["call_id"], "outcome": outcome})
            c = e["call"]
            print(f"[{i}/{len(todo)}] {c['language']} {c['annotator']} {c['args']} -> {outcome}", flush=True)
    finally:
        bridge.close()
        stop_jvm()
        shutil.rmtree(work, ignore_errors=True)


def _listdir(path: str) -> set[str]:
    return set(os.listdir(path)) if os.path.isdir(path) else set()


def _folder_mb(path: str) -> float:
    total = sum(os.path.getsize(os.path.join(d, f)) for d, _, files in os.walk(path) for f in files)
    return round(total / 1e6, 1)


def _result(item: dict, cache: str, folders: list[str], reported, error, seconds) -> dict:
    observed = folders[0] if len(folders) == 1 else None
    proof = None
    if observed:
        path = os.path.join(cache, observed)
        proof = asdict(prove(DirArchive(path), observed, int(_folder_mb(path) * 1e6)))
    return {"call_id": item["call_id"], "event": "result", "expected_key": item["expected_key"],
            "observed_key": observed, "new_folders": folders, "proof": proof, "reported": reported,
            "error": error, "seconds": seconds}


def _show(rec: dict) -> None:
    verdict = "match" if rec["observed_key"] == rec["expected_key"] else "MISMATCH"
    took = f"{rec['seconds']}s" if rec["seconds"] is not None else "-"
    print(f"   -> {verdict}: {rec['observed_key']} | engine reported {rec['reported']} | "
          f"{took}{' | ' + rec['error'] if rec['error'] else ''}", flush=True)


def run_part_b(plan: list[list[dict]], out_dir: str, memory: str = "8G") -> None:
    obs_path = os.path.join(out_dir, "part_b_observations.jsonl")
    total = sum(len(b) for b in plan)
    n_done = len(done_ids(obs_path))
    for n, batch in enumerate(plan, 1):
        todo = [i for i in batch if i["call_id"] not in done_ids(obs_path)]
        if not todo:
            continue
        work = os.path.join(out_dir, "part_b_work", f"batch_{n}")
        cache, tmp = os.path.join(work, "cache"), os.path.join(work, "tmp")
        free = shutil.disk_usage(out_dir).free / 1e9
        print(f"== batch {n}/{len(plan)}: {len(todo)} models, {sum(i['size_mb'] for i in todo) / 1000:.2f} GB, "
              f"{free:.0f} GB disk free", flush=True)

        # A call that was running when the runtime died: record what it left behind, do not retry it.
        claimed = {d.get("observed_key") for d in _events(obs_path)}
        for item in [i for i in todo if i["call_id"] in started_ids(obs_path)]:
            folders = new_model_folders(claimed, _listdir(cache))
            rec = _result(item, cache, folders, None, "the runtime died during this call (likely out of memory)", None)
            _append(obs_path, rec)
            claimed |= set(folders)
            n_done += 1
            print(f"[{n_done}/{total}] {item['call']['annotator']} {item['expected_key']}", flush=True)
            _show(rec)
        todo = [i for i in todo if i["call_id"] not in done_ids(obs_path)]

        spark = None
        try:
            for item in todo:
                if spark is None or not _alive(spark):
                    stop_jvm()
                    spark = start_jvm(cache, tmp, memory)
                n_done += 1
                print(f"[{n_done}/{total}] {item['call']['annotator']} {item['expected_key']} "
                      f"({item['size_mb']} MB, {item['why']})", flush=True)
                if _observe(item, spark, cache, obs_path)["error"]:
                    # A failed load can leave this SparkContext broken for every later task, e.g. two
                    # models' ONNX files sharing a name (see OnnxWrapper.addFileOnce): start a new one.
                    stop_jvm()
                    spark = None
        finally:
            stop_jvm()
            shutil.rmtree(work, ignore_errors=True)
    print(f"Part B: {len(done_ids(obs_path))} of {total} observed", flush=True)


def _observe(item: dict, spark, cache: str, obs_path: str, retry: bool = False) -> dict:
    _append(obs_path, {"call_id": item["call_id"], "event": "start"})
    before = _listdir(cache)
    out, reported, error, t0 = None, None, None, time.time()
    try:
        out = call_model(call_from_entry(item), spark)
        reported = reported_engines(out)
    except Exception as e:  # noqa: BLE001 - every outcome is recorded
        error = _error(e)
    del out
    rec = _result(item, cache, new_model_folders(before, _listdir(cache)), reported, error, round(time.time() - t0, 1))
    if retry:
        rec["retry"] = True
    _append(obs_path, rec)
    _show(rec)
    return rec


def retry_part_b(plan: list[list[dict]], out_dir: str, memory: str = "8G") -> None:
    """Run every call whose result is an error again, each alone: its own new JVM and empty folders.
    The retry's result is the one that counts."""
    obs_path = os.path.join(out_dir, "part_b_observations.jsonl")
    first = {d["call_id"]: d for d in _events(obs_path) if d.get("event") == "result"}
    for item in (i for b in plan for i in b if i["call_id"] in died_in_retry_ids(obs_path)):
        # keep the first attempt's download check; only the load is unknown
        rec = dict(first[item["call_id"]], reported=None, retry=True, seconds=None,
                   error="the runtime died during the retry (likely out of memory)")
        _append(obs_path, rec)
        print(item["call"]["annotator"], item["expected_key"], "-> the runtime died during its retry", flush=True)
    again = retry_ids(obs_path)
    items = [i for b in plan for i in b if i["call_id"] in again]
    print(f"Part B retry: {len(items)} calls that raised an error, each in a new Spark", flush=True)
    for n, item in enumerate(items, 1):
        work = os.path.join(out_dir, "part_b_work", f"retry_{n}")
        cache = os.path.join(work, "cache")
        print(f"[{n}/{len(items)}] {item['call']['annotator']} {item['expected_key']} ({item['size_mb']} MB)", flush=True)
        try:
            stop_jvm()
            spark = start_jvm(cache, os.path.join(work, "tmp"), memory)
            _observe(item, spark, cache, obs_path, retry=True)
        finally:
            stop_jvm()
            shutil.rmtree(work, ignore_errors=True)
