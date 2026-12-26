import hashlib
import json
import math
import re
import shutil
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

from .config import DATA, RESULTS, Model, all_models, slug
from .run import KLD_CHUNKS
from .data import WIKITEXT_SHA256
from .suites import SUITES, load


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _read(path: Path):
    _check(path.is_file(), f"missing {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _id(it):
    return str(it.get("id") or it.get("task_id") or it.get("key"))


def validate(m: Model, root: Path = RESULTS, full_offload: bool = False):
    """Check a complete ladder against the frozen inputs, without loading or rescoring any model."""
    quality = root / m.slug / "quality"
    ref = _read(quality / f"{m.reference}.json")
    env = ref["tasks_env"]
    gpu = env["gpu"]
    build = env["llama_cpp"]
    _check(gpu != "CPU" and build != "unknown", "invalid quality environment")
    ids = {s: {_id(it) for it in load(s)} for s in SUITES}
    fingerprints = ref.get("input_sha256")
    protocol_keys = ("input_sha256", "scoring_sha256", "task_settings")
    _check(all(ref.get(k) is None for k in protocol_keys) or all(ref.get(k) is not None for k in protocol_keys),
           "incomplete protocol evidence")
    if fingerprints is not None:
        scoring = ref["scoring_sha256"]
        _check(set(scoring) == {"suites.py", "ifeval.py", "client.py"} and
               all(isinstance(h, str) and re.fullmatch(r"[a-f0-9]{64}", h) for h in scoring.values()),
               "invalid scoring hashes")
        _check(ref["task_settings"].get("longctx_workers") == ref["tasks"]["longctx"].get("workers"),
               "long-context settings differ from measured tasks")
        expected_hashes = {s: hashlib.sha256((DATA / f"{s}.jsonl").read_bytes()).hexdigest() for s in SUITES}
        expected_hashes["wikitext"] = WIKITEXT_SHA256
        _check(fingerprints == expected_hashes, "input hashes differ from the frozen datasets")
    if "--chat-template" in m.server_args:
        _check((ref.get("task_settings") or {}).get("server_args") == m.server_args,
               "recorded chat template differs from the pinned model config")
    total = 0
    for q, filename in m.quants.items():
        tag = f"{m.slug}/{q}"
        r = _read(quality / f"{q}.json")
        _check(r["quant"] == q and r["model"] == m.name and r["file"] == filename
               and r["reference"] == (q == m.reference), f"{tag}: model metadata mismatch")
        _check(not m.revision or r.get("revision") == m.revision, f"{tag}: wrong model revision")
        _check(r.get("input_sha256") == fingerprints, f"{tag}: inconsistent input hashes")
        for key in ("scoring_sha256", "task_settings"):
            _check(r.get(key) == ref.get(key), f"{tag}: inconsistent {key}")
        _check(_number(r.get("size_gb")) and r["size_gb"] > 0, f"{tag}: invalid file size")
        _check(r["tasks_env"] == env and r["kld_env"] == {**env, "chunks": KLD_CHUNKS},
               f"{tag}: inconsistent quality environment or KL chunks")
        keys = ["ppl"] if q == m.reference else ["ppl", "ppl_ratio", "kld_mean", "kld_p99", "kld_max", "same_top_p"]
        _check(all(_number(r["kld"].get(k)) for k in keys), f"{tag}: missing KL metrics")
        _check(set(r["tasks"]) == set(SUITES), f"{tag}: incomplete suites")
        _check(r["tasks"]["longctx"].get("workers") == ref["tasks"]["longctx"].get("workers"),
               f"{tag}: inconsistent long-context concurrency")
        for suite, expected in ids.items():
            path = quality / "items" / q / f"{suite}.jsonl"
            _check(path.is_file(), f"{tag}/{suite}: missing item outcomes")
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            _check(len(rows) == len(expected) and {x["id"] for x in rows} == expected,
                   f"{tag}/{suite}: item IDs differ from frozen suite")
            _check(all(type(x["ok"]) is bool and not x.get("error") and not x["content"].startswith("ERROR:") for x in rows),
                   f"{tag}/{suite}: request errors or invalid outcomes")
            score = r["tasks"][suite]
            _check(score["n"] == len(rows) and score["score"] == round(100 * sum(x["ok"] for x in rows) / len(rows), 2),
                   f"{tag}/{suite}: score does not match item outcomes")
            total += len(rows)
        s = _read(root / m.slug / "speed" / slug(gpu) / f"{q}.json")
        _check(s["quant"] == q and s["model"] == m.name and s["gpu"]["name"] == gpu and s["llama_cpp"] == build,
               f"{tag}: speed environment mismatch")
        _check(not m.revision or s.get("revision") == m.revision, f"{tag}: wrong speed model revision")
        _check(all(_number(s["bench"].get(k)) and s["bench"][k] > 0 for k in ("pp512", "tg128", "ngl")),
               f"{tag}: incomplete throughput")
        _check(set(s["vram"]) == {"8192", "32768"}, f"{tag}: missing VRAM contexts")
        for ctx, v in s["vram"].items():
            _check(type(v["fits"]) is bool, f"{tag}/{ctx}: invalid fit flag")
            if v["fits"]:
                layers = str(v.get("layers_on_gpu", "")).split("/")
                _check(len(layers) == 2 and layers[0] == layers[1] and layers[0].isdigit() and int(layers[0]) > 0,
                       f"{tag}/{ctx}: partial offload reported as full")
                total_mib = v["total_mib"]
                _check(_number(total_mib) and total_mib > 0 and
                       abs(sum(v["buffers_mib"].values()) - total_mib) <= .11, f"{tag}/{ctx}: VRAM total mismatch")
            elif full_offload:
                raise ValueError(f"{tag}/{ctx}: didn't fully offload")
        if full_offload:
            _check(s["bench"]["ngl"] == 99, f"{tag}: throughput used partial offload")
    print(f"validated {m.name}: {len(m.quants)} variants, {total:,} item outcomes, {gpu}, {build}")
    for s in SUITES:
        if ref["tasks"][s]["score"] == 0:
            print(f"warning: {s} has a zero reference score; retention is undefined")


def ingest(archive, root: Path = RESULTS):
    """Stage and validate the saved run before touching any published result files."""
    models = {m.slug: m for m in all_models()}
    with tempfile.TemporaryDirectory() as d, zipfile.ZipFile(archive) as z:
        staged = Path(d)
        names = set()
        for info in z.infolist():
            if not info.filename.startswith("results/") or info.is_dir():
                continue
            p = PurePosixPath(info.filename)
            _check(".." not in p.parts and "\\" not in info.filename, f"unsafe archive path: {info.filename}")
            if len(p.parts) < 3 or "logs" in p.parts:
                continue  # skip summary.csv and logs; only copy model data
            _check(p.parts[1] in models, f"unknown model: {p.parts[1]}")
            _check(p not in names, f"duplicate archive path: {p}")
            names.add(p)
            dest = staged.joinpath(*p.parts[1:])
            dest.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, dest.open("wb") as out:
                shutil.copyfileobj(src, out)
        _check(bool(names), "archive contains no model results")
        for directory in sorted(staged.iterdir()):
            validate(models[directory.name], staged)
        for directory in staged.iterdir():
            shutil.copytree(directory, root / directory.name, dirs_exist_ok=True)
        print(f"ingested {len(names)} files")
