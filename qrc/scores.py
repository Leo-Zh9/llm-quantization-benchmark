"""Export and validate a score-only statistical cohort.

No generated response text or response metadata is part of the public format.
The exporter is intended for offline use on separately audited result archives.
"""
import argparse
import csv
import hashlib
import json
import math
import re
import shutil
import zipfile
from pathlib import Path

from .config import DATA, ROOT, load_model
from .data import WIKITEXT_SHA256

SUITES = ("coding", "math", "reasoning", "longctx", "tools", "instruct")
COUNTS = (80, 120, 120, 36, 80, 80)
# Frozen model ID, public configuration, version, archive byte count and SHA-256.
MODELS = (
    ("qwen3.5-0.8b", 15, 1345281, "210c259ca335ad73dd5f415f422a275262d22dd80b05d79d69e9876eca2046e9"),
    ("granite-4.0-h-micro", 17, 480984, "6562b7a01cca4f7e138256ab7c07173829b2a3353b6bd4ea4b8d8141c0ed84d4"),
    ("lfm2.5-1.2b-instruct", 20, 480255, "6a804ffae59d22599d54732a22a3eaa646ede122c5111f1d19e88bd4f3df5370"),
    ("granite-4.0-h-1b", 23, 449425, "ff09e3f36cc175f864c666f5f7b9c6de3b7e1f10ff0286c423ceac85e4b361a8"),
    ("minicpm5-1b", 25, 499285, "85ad52c2f15f75393b914b8596408c855f31385a1e215d42ae4b0ff8a149e89e"),
)
HEADER = ("suite_id", "item_index", "ok")
METRICS = ("size_gb", "ppl", "ppl_ratio", "kld_mean", "kld_p99", "kld_max", "same_top_p",
           "pp512", "pp512_sd", "tg128", "tg128_sd", "vram_8192_mib", "vram_32768_mib")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(content):
    return hashlib.sha256(content).hexdigest()


def fingerprints():
    inputs = {s: digest((DATA / f"{s}.jsonl").read_bytes()) for s in SUITES}
    inputs["wikitext"] = WIKITEXT_SHA256
    scoring = {name: digest((ROOT / "qrc" / name).read_bytes())
               for name in ("suites.py", "ifeval.py", "client.py")}
    return inputs, scoring


def frozen_ids():
    result = []
    for suite, count in zip(SUITES, COUNTS):
        rows = [json.loads(line) for line in (DATA / f"{suite}.jsonl").read_text().splitlines()]
        ids = [str(x.get("id") or x.get("task_id") or x.get("key")) for x in rows]
        require(len(ids) == len(set(ids)) == count, "invalid frozen fixture IDs")
        result.append(ids)
    return result


def path_for(root, model_id, variant_id):
    return root / f"{model_id}_{variant_id}.csv"


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def exact_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def metadata_template(registry=MODELS):
    inputs, scoring = fingerprints()
    models = []
    for model_id, (slug, version, size, sha) in enumerate(registry):
        model = load_model(slug)
        models.append({"model_id": model_id, "slug": slug, "revision": model.revision,
                       "archive_version": version, "archive_bytes": size, "archive_sha256": sha,
                       "variants": list(model.quants), "reference_id": list(model.quants).index(model.reference),
                       "server_args": model.server_args, "chat_template_kwargs": model.chat_template_kwargs})
    return {"schema_version": 1, "gpu": "Tesla T4", "llama_cpp": "b13350 (557d16642)",
            "context": 32768, "slots": 4, "longctx_workers": 1, "kl_chunks": 40,
            "suite_names": list(SUITES), "suite_counts": list(COUNTS), "input_sha256": inputs,
            "scoring_sha256": scoring, "models": models}


def read_outcomes(path, expected_ids):
    # Extract only the frozen ID and already audited boolean outcome.
    # Never serialize any content, prompt, tool call, or free-form output field.
    pairs = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        key = row.get("id")
        require(type(key) is str and key in expected_ids and key not in pairs
                and type(row.get("ok")) is bool and not row.get("error"),
                "invalid or duplicate private outcome ID")
        pairs[key] = row["ok"]
    require(set(pairs) == set(expected_ids), "missing private outcome ID")
    return [pairs[key] for key in expected_ids]


def export(root, sources, archives, previous=None):
    require(0 < len(sources) == len(archives) <= len(MODELS), "need matching audited roots and archives")
    offset = len(MODELS) - len(sources)
    require(bool(offset) == (previous is not None), "supply the previous public cohort for an append")
    if previous is not None:
        validate(previous, MODELS[:offset])
    require(not root.exists() or not any(root.iterdir()), "score directory must be empty")
    root.mkdir(parents=True, exist_ok=True)
    meta = metadata_template()
    ids = frozen_ids()
    summary = []
    if previous is not None:
        summary = exact_json(previous / "manifest.json")["summary"]
        for row in summary:
            name = path_for(root, row["model_id"], row["variant_id"]).name
            shutil.copyfile(previous / name, root / name)
    for model, src, archive in zip(meta["models"][offset:], sources, archives):
        model_id, slug = model["model_id"], model["slug"]
        require(archive.stat().st_size == model["archive_bytes"]
                and digest(archive.read_bytes()) == model["archive_sha256"], "archive fingerprint differs")
        with zipfile.ZipFile(archive) as z:
            require(z.testzip() is None, "archive CRC differs")

            def checked(rel):
                p = src / rel
                require(p.read_bytes() == z.read(f"results/{slug}/{rel}"), "audited source differs from archive")
                return p

            for variant_id, variant in enumerate(model["variants"]):
                r = exact_json(checked(f"quality/{variant}.json"))
                s = exact_json(checked(f"speed/tesla-t4/{variant}.json"))
                require(r["revision"] == s["revision"] == model["revision"] and r["quant"] == s["quant"] == variant,
                        "model or variant differs")
                require(r["input_sha256"] == meta["input_sha256"] and r["scoring_sha256"] == meta["scoring_sha256"],
                        "protocol fingerprint differs")
                require(r["tasks_env"] == {"gpu": meta["gpu"], "llama_cpp": meta["llama_cpp"]}
                        and r["kld_env"] == {**r["tasks_env"], "chunks": meta["kl_chunks"]}
                        and s["gpu"]["name"] == meta["gpu"] and s["llama_cpp"] == meta["llama_cpp"],
                        "environment differs")
                require(r["task_settings"] == {k: meta[k] for k in ("context", "slots", "longctx_workers")}
                        | {k: model[k] for k in ("server_args", "chat_template_kwargs")}, "task settings differ")
                counts = []
                with path_for(root, model_id, variant_id).open("w", newline="", encoding="ascii") as out:
                    writer = csv.writer(out, lineterminator="\n")
                    writer.writerow(HEADER)
                    for suite_id, (suite, expected) in enumerate(zip(SUITES, ids)):
                        outcomes = read_outcomes(checked(f"quality/items/{variant}/{suite}.jsonl"), expected)
                        passed = sum(outcomes)
                        require(r["tasks"][suite]["n"] == len(outcomes)
                                and r["tasks"][suite]["score"] == round(100*passed/len(outcomes), 2),
                                "audited score does not reconcile")
                        counts.append(passed)
                        writer.writerows((suite_id, i, int(ok)) for i, ok in enumerate(outcomes))
                require(s["bench"]["ngl"] == 99 and all(s["vram"][ctx]["fits"] is True
                        for ctx in ("8192", "32768")), "not full offload")
                metrics = {"size_gb": r["size_gb"], **{k: r["kld"].get(k) for k in METRICS[1:7]},
                           **{k: s["bench"][k] for k in METRICS[7:11]},
                           **{f"vram_{ctx}_mib": s["vram"][ctx]["total_mib"] for ctx in ("8192", "32768")}}
                summary.append({"model_id": model_id, "variant_id": variant_id, "passed": counts,
                                "metrics": metrics})
    meta["summary"] = summary
    (root / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="ascii")
    validate(root)


def validate(root, registry=MODELS):
    """Check every public row, ID, schema field, and aggregate against the frozen protocol."""
    manifest_bytes = (root / "manifest.json").read_bytes()
    meta = json.loads(manifest_bytes)
    require(manifest_bytes == (json.dumps(meta, indent=2) + "\n").encode("ascii"),
            "noncanonical manifest serialization")
    summary = meta.pop("summary")
    require(json.dumps(meta, sort_keys=True) == json.dumps(metadata_template(registry), sort_keys=True),
            "public provenance/schema differs")
    expected = {(m["model_id"], v) for m in meta["models"] for v in range(len(m["variants"]))}
    require(len(summary) == len(expected), "wrong number of variants")
    seen = set()
    total = 0
    for row in summary:
        require(set(row) == {"model_id", "variant_id", "passed", "metrics"}, "unexpected summary fields")
        mid, vid = row["model_id"], row["variant_id"]
        pair = (mid, vid)
        require(type(mid) is type(vid) is int and pair in expected and pair not in seen, "unknown variant")
        seen.add(pair)
        metrics = row["metrics"]
        require(set(metrics) == set(METRICS), "unexpected metric fields")
        reference = vid == meta["models"][mid]["reference_id"]
        require(all((metrics[k] is None if reference and k in METRICS[2:7] else finite(metrics[k]))
                    for k in METRICS), "invalid metric values")
        p = path_for(root, mid, vid)
        lines = p.read_text(encoding="ascii").splitlines()
        require(lines and lines[0] == ",".join(HEADER), "incorrect outcome columns")
        expected_ids = [(sid, i) for sid, count in enumerate(COUNTS) for i in range(count)]
        require(len(lines) == 1 + len(expected_ids), "incorrect outcome count")
        counts = [0] * len(SUITES)
        for line, (sid, i) in zip(lines[1:], expected_ids):
            require(line in (f"{sid},{i},0", f"{sid},{i},1"), "noncanonical or nonboolean outcome")
            counts[sid] += int(line[-1])
        require(row["passed"] == counts and all(type(x) is int for x in row["passed"]), "aggregate differs")
        total += len(expected_ids)
    require(total == len(expected) * sum(COUNTS) and seen == expected, "cohort incomplete")
    expected_files = {"manifest.json"} | {path_for(root, *pair).name for pair in expected}
    require({p.name for p in root.iterdir()} in (expected_files, expected_files | {"README.md"}),
            "unexpected public score files")
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "scores")
    parser.add_argument("--sources", nargs="+", type=Path)
    parser.add_argument("--archives", nargs="+", type=Path)
    parser.add_argument("--previous", type=Path, help="validated earlier public score cohort")
    args = parser.parse_args()
    if args.sources or args.archives or args.previous:
        require(args.sources and args.archives, "supply both sources and archives")
        export(args.root, args.sources, args.archives, args.previous)
    print(f"{validate(args.root):,} score-only outcomes verified")


if __name__ == "__main__":
    main()
