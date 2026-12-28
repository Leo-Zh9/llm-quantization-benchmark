"""Fresh, coding-isolated Qwen3-1.7B ladder. Private audit only."""
import argparse
import hashlib
import json
import math
import os
import subprocess
import time
import zipfile
from pathlib import Path

from huggingface_hub import get_hf_file_metadata, hf_hub_download, hf_hub_url

from . import config, controlled_coding as coding, controlled_recipe as recipe
from . import controlled_smoke as smoke, data, llama, run, scores

COHORT = "qwen3-1.7b-coding-isolated-v1"
MODEL = "qwen3-1.7b"
REPO = "unsloth/Qwen3-1.7B-GGUF"
REVISION = "d7f544eead698dbd1f15126ef60b45a1e1933222"
BUILD = recipe.BUILD
PREFLIGHT_SHA = "0bf70947907f30c617fac59eda64230b91f530c007f4344ba7066f8d9381d9b5"
PREFLIGHT_BYTES = 17530
PINS = {
    "BF16": (3447349568, "3412cc86f04dd7b49cb5fe05249690a95d643ee0f1f980cd5e777a8f40eb37f9"),
    "Q8_0": (1834426944, "0becaa825564295d82e9af4d008bca5f8b7f5f73bf1c6a0b58f7c53ef26b47fd"),
    "Q5_K_M": (1257880128, "b0949de5b2e06cbed6aa96517f9bd8afb334584b6f95ee83479292ff4bdd8ed3"),
    "Q4_K_M": (1107409472, "b139949c5bd74937ad8ed8c8cf3d9ffb1e99c866c823204dc42c0d91fa181897"),
}
FROZEN_INPUTS = {'coding': '0aae3e9dba12ec7582ce24424814a8c7e65c15c32c231eee00de71b986e682ea', 'math': 'e5283c7294c38a3526fa9e2e9f1681459b3b05fa5fcf8f9e0db9dd1128f73c4b', 'reasoning': 'd7005f60da4cd8e463f692082e903f550ad271e57cd095b3f95d3a115fb5a604', 'longctx': '03f5a05308048d76441b5f664911f85b93fd84f682504f536c6056d832908add', 'tools': 'c1698e5a17af55ba995161fdf141e67cda780f40445a2c3f547ca03d43323336', 'instruct': '358c060d303a7ab9b14d01a78ed106f8a110c3ce4dfa47f4c55d057e52fe1c28', 'wikitext': '173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08'}
FROZEN_SCORERS = {'suites.py': '6559bdf7283e680e16654b6a4932e90a8f1965ed32c23e30e5867629868ac57d', 'ifeval.py': '1e349cc168526049bf3e4c87b51a53bcb72ad1695b371dab895da8cd9b30f9e9', 'client.py': '054b273c4ef6df3874303647d7c299f96dd54152499f6a12183af455223c0041'}
QUANTS = tuple(PINS)
SUITES = tuple(scores.SUITES)
COUNTS = dict(zip(SUITES, scores.COUNTS))
LAYERS = 29
require = smoke.require


def protocol(model):
    inputs = run.input_fingerprints()
    scorers = {name: recipe.sha(Path(run.__file__).with_name(name))
               for name in ("suites.py", "ifeval.py", "client.py")}
    frozen_inputs, frozen_scorers = scores.fingerprints()
    require(inputs == frozen_inputs == FROZEN_INPUTS and scorers == frozen_scorers == FROZEN_SCORERS,
            "frozen protocol fingerprints differ")
    require(tuple(run.SUITES) == SUITES and all(len(run.load(s)) == COUNTS[s] for s in SUITES),
            "frozen suite order or counts differ")
    require(run.TASK_CTX == 32768 and run.TASK_SLOTS == 4 and run.KLD_CHUNKS == 40,
            "frozen task or KL configuration differs")
    return {"input_sha256": inputs, "scoring_sha256": scorers,
            "task_settings": {"context": 32768, "slots": 4, "longctx_workers": 1,
                              "server_args": list(model.server_args),
                              "chat_template_kwargs": dict(model.chat_template_kwargs),
                              "fit": "on", "log_verbosity": 4},
            "kl_chunks": 40}


def require_model(model):
    require(model.repo == REPO and model.revision == REVISION
            and model.reference == "BF16" and tuple(model.quants) == QUANTS
            and model.quants == {q: f"Qwen3-1.7B-{q}.gguf" for q in QUANTS}
            and model.server_args == ["--reasoning", "off"]
            and model.chat_template_kwargs == {"enable_thinking": False},
            "pinned model or native template configuration differs")


def check_file(path, size, digest):
    path = smoke.regular(path.parent, path.name)
    require(path.stat().st_size == size and recipe.sha(path) == digest, "verified file changed")


def check_header(header):
    require(header["metadata"].get("general.architecture") == "qwen3"
            and header["metadata"].get("qwen3.block_count") == LAYERS - 1
            and len(header["tensors"]) == 310, "pinned Qwen3 header differs")


def download_verified(model, q, source_header):
    name = model.quants[q]
    size, digest = PINS[q]
    target = model.dir / name
    require(not target.exists() and not model.path(q).exists(), "model directory is not fresh")
    remote = get_hf_file_metadata(hf_hub_url(model.repo, name, revision=REVISION), token=False)
    require((remote.commit_hash, remote.size, remote.etag) == (REVISION, size, digest),
            "pinned remote model metadata changed")
    path = Path(hf_hub_download(model.repo, name, revision=REVISION, local_dir=model.dir,
                                token=False, force_download=True))
    require(path.resolve() == target.resolve(), "unexpected downloaded file")
    check_file(path, size, digest)
    header = recipe.local_header(path)
    check_header(header)
    if q == model.reference:
        source_header = header
        require(set(header["parameters_by_type"]) <= {"BF16", "F32"}, "reference source precision differs")
        converted = model.path(q)
        result = subprocess.run([config.exe("llama-quantize"), str(path), str(converted), "F16"],
                                check=True, capture_output=True, text=True, timeout=1200)
        recipe.require_build(result.stdout + result.stderr)
        check_file(path, size, digest)
        require(converted.is_file() and not converted.is_symlink(), "unexpected F16 output")
        derived = recipe.local_header(converted)
        check_header(derived)
        recipe.require_shapes(source_header, derived)
        require(set(derived["parameters_by_type"]) <= {"F16", "F32"}, "reference conversion precision differs")
        path.unlink()
    else:
        require(source_header is not None, "missing reference header")
        recipe.require_shapes(source_header, header)
    local = smoke.regular(model.dir, model.path(q).name)
    verified = {"source_bytes": size, "source_sha256": digest,
                "local_bytes": local.stat().st_size, "local_sha256": recipe.sha(local)}
    if q != model.reference:
        require((verified["local_bytes"], verified["local_sha256"]) == (size, digest), "variant checksum differs")
    return source_header, verified


def binary_evidence():
    names = ("llama-server", "llama-quantize", "llama-perplexity", "llama-bench")
    paths = {name: Path(config.exe(name)).resolve(strict=True) for name in names}
    require(len({p.parent for p in paths.values()}) == 1, "binary build directory differs")
    require(config.llama_build() == BUILD, "server build differs")
    for name in ("llama-perplexity", "llama-bench"):
        version = subprocess.run([str(paths[name]), "--version"], capture_output=True, text=True,
                                 check=True, timeout=15)
        recipe.require_build(version.stdout + version.stderr)
    # llama-quantize prints its build at conversion, not via --version.
    return {name: {"sha256": recipe.sha(p), "build": BUILD} for name, p in paths.items()}


def verify_environment(gpu, binaries):
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == gpu["uuid"] and not llama.CPU,
            "selected GPU changed")
    from . import gpu_probe
    if gpu_probe.enabled():
        actual = gpu_probe.actual_selected()
    else:
        actual = subprocess.check_output(["nvidia-smi", "-i", "0",
            "--query-gpu=uuid,pci.bus_id,name,memory.total,driver_version",
            "--format=csv,noheader,nounits"], text=True, timeout=15).strip().split(",")
    require([p.strip() for p in actual] == [gpu["uuid"], gpu["pci_bus_id"], "Tesla T4",
            str(gpu["vram_mib"]), gpu["driver"]], "physical GPU identity changed")
    require(binary_evidence() == binaries, "binary evidence changed")


def read_preflight(path):
    require(path.is_file() and path.stat().st_size == PREFLIGHT_BYTES
            and recipe.sha(path) == PREFLIGHT_SHA, "unverified v26 compatibility evidence")
    # The aggregate log is already independently reviewed; no raw responses
    # or previous model bytes are reused.
    text = path.read_text()
    require("COMPATIBILITY VERIFIED; no grading or archive" in text
            and "COMPATIBILITY FAILED" not in text, "v26 compatibility not complete")


def full_marker(log):
    evidence = smoke.offload_evidence(log)
    require(evidence == {"status": "full", "offloaded": LAYERS, "total": LAYERS},
            "full placement not independently observed")
    return evidence


def kld_metrics(value, reference):
    keys = {"ppl"} if reference else {"ppl", "ppl_ratio", "kld_mean", "kld_p99", "kld_max", "same_top_p"}
    require(set(value) == keys and all(type(v) in (int, float) and math.isfinite(v) for v in value.values())
            and value["ppl"] > 0, "invalid KL metrics")
    if not reference:
        require(value["ppl_ratio"] > 0 and 0 <= value["kld_mean"] <= value["kld_max"]
                and 0 <= value["kld_p99"] <= value["kld_max"]
                and 0 <= value["same_top_p"] <= 100, "invalid KL range")


def bench_metrics(value):
    require(value.get("ngl") == 99 and all(type(value.get(k)) in (int, float)
            and math.isfinite(value[k]) and value[k] >= 0
            for k in ("pp512", "pp512_sd", "tg128", "tg128_sd"))
            and min(value["pp512"], value["tg128"]) > 0, "invalid full-placement-request throughput")


def outcome_path(root, q, suite):
    return root / "quality" / "items" / q / f"{suite}.jsonl"


def native_count(rows):
    return sum(bool(row.get("tool_calls")) and all(isinstance(c, dict)
        and isinstance(c.get("name"), str) and bool(c["name"])
        and isinstance(c.get("arguments"), dict) and "__unparsed__" not in c["arguments"]
        for c in row["tool_calls"]) for row in rows)


def row_summary(rows):
    require(all(type(row["ok"]) is bool and not row.get("error")
                and isinstance(row["content"], str) and not row["content"].startswith("ERROR:")
                for row in rows), "invalid outcome row")
    return {"n": len(rows), "correct": sum(row["ok"] for row in rows)}


def execute(directory, compatibility, budget_minutes=165):
    require(90 <= budget_minutes <= 165, "private ladder budget must be 90 to 165 minutes")
    deadline = time.monotonic() + budget_minutes * 60
    def remaining():
        require(time.monotonic() < deadline, "private ladder budget exhausted")

    read_preflight(compatibility)
    model = config.load_model(MODEL)
    require_model(model)
    frozen = protocol(model)
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "0" and not llama.CPU
            and config.gpu()["name"] == "Tesla T4", "physical T4 GPU 0 is required")
    directory.mkdir(exist_ok=False)
    summary = {"cohort": COHORT, "status": "running", "private_only": True,
               "historical_comparison": "separate coding-isolated cohort",
               "compatibility_log_sha256": PREFLIGHT_SHA, "model_repo": REPO,
               "model_revision": REVISION, "build": BUILD, "budget_minutes": budget_minutes,
               "total_requests": len(QUANTS) * sum(COUNTS.values()), **frozen, "roles": {}}
    def save():
        (directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    save()
    original = run.SUITES["coding"]
    try:
        summary["coding_isolation"] = coding.preflight(original[1], run.load("coding"),
                                                        data.get(data.SOURCES["humaneval"]))
        summary["coding_adapter_sha256"] = recipe.sha(Path(coding.__file__))
        run.SUITES["coding"] = (original[0], coding.constrained_score(original[1]))
        remaining()
        gpu = recipe.selected_gpu()
        require(gpu["name"] == "Tesla T4" and gpu["vram_mib"] >= 14000, "GPU differs")
        llama.require_gpu()
        binaries = binary_evidence()
        summary.update(gpu=gpu, binaries=binaries)
        save()
        source_header = None
        base_logits = directory / "reference-logits.bin"
        logits = None
        model.server_args = list(model.server_args) + ["-lv", "4"]
        for q in QUANTS:
            remaining()
            verify_environment(gpu, binaries)
            source_header, pin = download_verified(model, q, source_header)
            record = summary["roles"][q] = {"artifact": pin}
            save()
            def check_model():
                check_file(model.path(q), pin["local_bytes"], pin["local_sha256"])
            check_model()
            if q != model.reference:
                require(logits is not None, "missing pinned reference logits")
                check_file(base_logits, *logits)
            kld = llama.kld(model.path(q), base_logits, directory / "private-logs" / q / "kl.log",
                            run.KLD_CHUNKS, make_base=q == model.reference)
            kld_metrics(kld, q == model.reference)
            if q == model.reference:
                p = smoke.regular(directory, base_logits.name)
                require(p.stat().st_size > 0, "empty reference logits")
                logits = p.stat().st_size, recipe.sha(p)
                summary["reference_logits"] = {"bytes": logits[0], "sha256": logits[1]}
            check_file(base_logits, *logits)
            check_model()
            record["kld"] = kld
            remaining()
            def attest(path):
                record["offload"] = full_marker(smoke.regular(path.parent, path.name).read_text(errors="replace"))
                save()
            def after_suite(_name, _result):
                remaining()
            run.run_tasks(model, q, directory / "quality", list(SUITES),
                          on_ready=attest, on_suite=after_suite)
            require(record.get("offload") == {"status": "full", "offloaded": LAYERS, "total": LAYERS},
                    "missing task startup placement")
            record["suites"] = {}
            for suite in SUITES:
                path = outcome_path(directory, q, suite)
                require(run._suite_complete(path, suite, None), "frozen item outcomes differ")
                rows = [json.loads(line) for line in path.read_text().splitlines()]
                result = row_summary(rows)
                require(result["n"] == COUNTS[suite], "frozen item counts differ")
                if suite == "tools":
                    native = native_count(rows)
                    require(native > 0 and (q != model.reference or result["correct"] > 0),
                            "native tool compatibility failed")
                    result["native_json"] = native
                record["suites"][suite] = {**result, "sha256": recipe.sha(path)}
            check_model()
            verify_environment(gpu, binaries)
            speed = {}
            for ctx in run.VRAM_CTX:
                remaining()
                target = directory / "private-logs" / q
                value = llama.measure_vram(model.path(q), target, ctx, ["--reasoning", "off"])
                marker = full_marker(smoke.regular(target, f"vram-{ctx}.log").read_text(errors="replace"))
                require(value["fits"] is True and isinstance(value["total_mib"], (float, int))
                        and math.isfinite(value["total_mib"]) and value["total_mib"] > 0, "invalid VRAM probe")
                speed[str(ctx)] = {"total_mib": value["total_mib"], "offload": marker}
            remaining()
            bench = llama.bench(model.path(q))
            bench_metrics(bench)
            record["speed"] = {"vram": speed, "bench": bench}
            check_model()
            check_file(base_logits, *logits)
            save()
        remaining()
        verify_environment(gpu, binaries)
        model.server_args = ["--reasoning", "off"]
        require(protocol(model) == frozen, "frozen protocol changed during execution")
        require(recipe.sha(Path(coding.__file__)) == summary["coding_adapter_sha256"],
                "coding adapter changed")
        summary["status"] = "complete"
    except Exception:
        summary["status"] = "failed"
        raise
    finally:
        run.SUITES["coding"] = original
        save()
    return summary


def expected_files(root):
    return [root / "summary.json", *(outcome_path(root, q, suite) for q in QUANTS for suite in SUITES)]


def verify_archive(path):
    with zipfile.ZipFile(path) as archive:
        expected = {p.as_posix() for p in expected_files(Path("."))}
        names = archive.namelist()
        require(len(names) == len(expected) and set(names) == expected and archive.testzip() is None,
                "private archive whitelist or CRC differs")
        summary = json.loads(archive.read("summary.json"))
        require(summary["cohort"] == COHORT and summary["status"] == "complete"
                and summary["private_only"] is True and summary["total_requests"] == 2064
                and summary["coding_isolation"]["probes"] == "passed"
                and summary["coding_isolation"]["canonical_fixtures"] == 80
                and tuple(summary["roles"]) == QUANTS, "private archive summary incomplete")
        model = config.load_model(MODEL)
        require_model(model)
        expected_protocol = protocol(model)
        require(all(summary[key] == value for key, value in expected_protocol.items())
                and summary["compatibility_log_sha256"] == PREFLIGHT_SHA
                and summary["model_repo"] == REPO and summary["model_revision"] == REVISION
                and summary["build"] == BUILD and summary["coding_adapter_sha256"] == recipe.sha(Path(coding.__file__))
                and summary["historical_comparison"] == "separate coding-isolated cohort",
                "private archive provenance differs")
        require(summary["gpu"]["name"] == "Tesla T4" and summary["gpu"]["physical_index"] == 0
                and summary["gpu"]["cuda_visible_devices"] == summary["gpu"]["uuid"], "private archive GPU differs")
        from re import fullmatch
        for q in QUANTS:
            record = summary["roles"][q]
            pin = record["artifact"]
            require((pin["source_bytes"], pin["source_sha256"]) == PINS[q]
                    and pin["local_bytes"] > 0 and fullmatch("[a-f0-9]{64}", pin["local_sha256"])
                    and (q == "BF16" or (pin["local_bytes"], pin["local_sha256"]) == PINS[q]),
                    "private archive source/local artifact pin differs")
            require(tuple(record["suites"]) == SUITES, "private archive suite order differs")
            kld_metrics(record["kld"], q == "BF16")
            bench_metrics(record["speed"]["bench"])
            marker = {"status": "full", "offloaded": LAYERS, "total": LAYERS}
            require(record["offload"] == marker, "private archive placement differs")
            vram = record["speed"]["vram"]
            require(set(vram) == {"8192", "32768"} and all(entry["offload"] == marker
                    and type(entry["total_mib"]) in (int, float) and math.isfinite(entry["total_mib"])
                    and entry["total_mib"] > 0 for entry in vram.values()), "private archive VRAM differs")
            for suite in SUITES:
                data_ = archive.read(outcome_path(Path("."), q, suite).as_posix())
                stored = record["suites"][suite]
                require(hashlib.sha256(data_).hexdigest() == stored["sha256"], "private archive item hash differs")
                rows = [json.loads(line) for line in data_.splitlines()]
                expected_ids = [str(it.get("id") or it.get("task_id") or it.get("key")) for it in run.load(suite)]
                require([row["id"] for row in rows] == expected_ids and len(rows) == COUNTS[suite],
                        "private archive frozen IDs differ")
                metrics = row_summary(rows)
                require(all(stored[k] == v for k, v in metrics.items()), "private archive score differs")
                if suite == "tools":
                    require(stored["native_json"] == native_count(rows) > 0
                            and (q != "BF16" or metrics["correct"] > 0), "private archive native tools differ")
    return summary


def private_archive(root, target):
    summary = json.loads(smoke.regular(root, "summary.json").read_text())
    require(summary["cohort"] == COHORT and summary["status"] == "complete"
            and summary["private_only"] is True, "only complete private ladder may be archived")
    files = expected_files(root)
    for path in files:
        require(path.resolve() == path.absolute() and path.is_relative_to(root)
                and smoke.regular(path.parent, path.name) == path, "unsafe private archive member")
    require(not target.exists() and not target.is_symlink() and target.parent.resolve() == target.parent.absolute()
            and not target.is_relative_to(root), "archive must be a fresh private path outside run")
    stream = os.fdopen(os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb")
    try:
        with stream, zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in files:
                archive.write(path, path.relative_to(root).as_posix())
        verify_archive(target)
    except BaseException:
        target.unlink(missing_ok=True)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--compatibility", required=True, type=Path)
    parser.add_argument("--private-archive", required=True, type=Path)
    parser.add_argument("--budget-minutes", type=int, default=165)
    parser.add_argument("--fresh-private-ladder", action="store_true")
    args = parser.parse_args()
    if not args.fresh_private_ladder:
        parser.error("explicit --fresh-private-ladder required")
    try:
        execute(args.directory.resolve(), args.compatibility.resolve(), args.budget_minutes)
        private_archive(args.directory.resolve(), args.private_archive.absolute())
    except Exception as exc:
        print(f"Private ladder failed: {type(exc).__name__}", flush=True)
        raise SystemExit(1) from None
    print("Complete private ladder archived; no publication.", flush=True)


if __name__ == "__main__":
    main()
