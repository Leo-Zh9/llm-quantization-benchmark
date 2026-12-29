"""Fresh K2-Horizon 0.9B four-format ladder on the frozen five noncoding suites."""

import argparse
import hashlib
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

from huggingface_hub import get_hf_file_metadata, hf_hub_download, hf_hub_url

from . import config, controlled_recipe as recipe, gpu_probe, llama
from . import noncoding_runner as runtime, noncoding_scores as evidence
from .controlled_smoke import offload_evidence

require = evidence.require
COHORT = evidence.K2
MODEL = "k2-horizon-0.9b"
REPO = evidence.K2_REPO
REVISION = evidence.REVISIONS[COHORT]
LICENSE = evidence.K2_LICENSE
BUILD = evidence.BUILD
TEMPLATE_SHA = "f6e3cd6dbf0f95016fff531f41f921dee541025733c14580a881cf5a5f9fa750"
PINS = dict(zip(evidence.ROLES[COHORT], evidence.K2_PINS))
BINS = ("llama-server", "llama-quantize", "llama-bench")
COMPAT_SOURCE = "8a4381104b14c64388554dbdabe02156281828d2"
COMPAT_TREE = "15bfcacf67d8e438818b855a492bf41661c43a5d"
MIN_FREE_BYTES = 25 * 1024**3

def file_pin(path):
    require(path.is_absolute() and path.resolve(strict=True) == path and path.is_file()
            and not path.is_symlink() and path.stat().st_nlink == 1, "nonregular artifact")
    return path.stat().st_size, recipe.sha(path)


def check_header(header):
    meta = header["metadata"]
    template = meta.get("tokenizer.chat_template")
    require(meta.get("general.architecture") == "k2-horizon" and meta.get("k2-horizon.block_count") == 28
            and meta.get("k2-horizon.context_length") == 131072 and len(header["tensors"]) == 255
            and header["parameters"] == 1078285824 and type(template) is str
            and hashlib.sha256(template.encode("utf-8")).hexdigest() == TEMPLATE_SHA
            and "<|ifm|im_start|>" in template and "<ifm|tool_calls>" in template, "header or template differs")


def get_model():
    path = config.MODEL_CONFIGS / f"{MODEL}.yaml"
    require(path.resolve(strict=True) == path and path.is_file(), "model config differs")
    m = config.load_model(str(path))
    require((m.slug, m.repo, m.revision, m.license, m.reference) == (MODEL, REPO, REVISION, LICENSE, "BF16")
            and tuple(m.quants) == tuple(PINS) and m.quants == {q: f"K2-Horizon-1B-{q}.gguf" for q in PINS}
            and m.server_args == ["--reasoning", "off"] and m.chat_template_kwargs == {"enable_thinking": False}
            and m.dir == config.MODELS_DIR / MODEL / REVISION
            and m.dir.resolve(strict=False) == m.dir and not config.MODELS_DIR.exists()
            and not config.MODELS_DIR.is_symlink(), "model settings or scratch differs")
    return m


def binaries():
    directory = config.LLAMA_DIR
    require(directory.is_dir() and directory.resolve(strict=True) == directory, "binary directory differs")
    out = {}
    for name in BINS:
        path = Path(config.exe(name))
        require(path.parent == directory and os.access(path, os.X_OK), "binary path differs")
        out[name] = file_pin(path)[1]
    require(out == evidence.K2_BINARIES, "compatible executable pins differ")
    require(config.llama_build() == BUILD, "server build differs")
    ver = subprocess.run([config.exe("llama-bench"), "--version"], check=True, capture_output=True,
                         text=True, timeout=15)
    recipe.require_build(ver.stdout + ver.stderr)
    return out


def inspect_t4():
    result = subprocess.run([config.exe("llama-server"), "--list-devices"], check=True,
                            capture_output=True, text=True, timeout=30)
    rows = re.findall(r"^\s*CUDA\d+:.*$", result.stdout + result.stderr, re.M)
    require(len(rows) == 1 and re.fullmatch(r"\s*CUDA0: Tesla T4 \([^\r\n]+\)\s*", rows[0]),
            "unexpected CUDA device enumeration")


def same_hardware(gpu, pins):
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == gpu["uuid"] and not llama.CPU and gpu_probe.enabled()
            and gpu_probe.actual_selected() ==
            [gpu["uuid"], gpu["pci_bus_id"], "Tesla T4", str(gpu["vram_mib"]), gpu["driver"]],
            "hardware identity changed")
    require(binaries() == pins, "executable identity changed")
    inspect_t4()


def download(m, role, source_header):
    name = m.quants[role]
    target, local = m.dir / name, m.path(role)
    require(not target.exists() and not target.is_symlink() and not local.exists() and not local.is_symlink(),
            "model path not fresh")
    size, digest = PINS[role]
    meta = get_hf_file_metadata(hf_hub_url(REPO, name, revision=REVISION), token=False)
    require((meta.commit_hash, meta.size, meta.etag) == (REVISION, size, digest), "remote pin differs")
    path = Path(hf_hub_download(REPO, name, revision=REVISION, local_dir=m.dir, token=False, force_download=True))
    require(path == target and file_pin(path) == (size, digest), "downloaded artifact differs")
    header = recipe.local_header(path, model_metadata=True)
    check_header(header)
    if role == "BF16":
        source_header = header
        require(set(header["parameters_by_type"]) <= {"BF16", "F32"}, "reference precision differs")
        result = subprocess.run([config.exe("llama-quantize"), str(path), str(local), "F16"],
                                check=True, capture_output=True, timeout=1800)
        # The pinned metadata logger can split UTF-8 characters. Repair only
        # diagnostics for the fixed build check, not artifact or task data.
        recipe.require_build(result.stdout.decode("utf-8", errors="replace") +
                             result.stderr.decode("utf-8", errors="replace"))
        require(file_pin(path) == (size, digest), "reference source changed")
        local_pin = file_pin(local)
        derived = recipe.local_header(local, model_metadata=True)
        check_header(derived)
        recipe.require_shapes(source_header, derived)
        require(set(derived["parameters_by_type"]) <= {"F16", "F32"} and local_pin[1] != digest,
                "reference conversion differs")
        path.unlink()
    else:
        require(source_header is not None, "reference shapes absent")
        recipe.require_shapes(source_header, header)
        local_pin = file_pin(local)
        require(local_pin == (size, digest), "quantized artifact changed")
    return source_header, (size, digest), local_pin


def attest(log):
    marker = offload_evidence(evidence.strict_read(log, log.parent, 32*1024**2).decode("utf-8", errors="replace"))
    require(marker == {"status": "full", "offloaded": 29, "total": 29}, "full layer placement not observed")
    return 29


def expected_compatibility():
    plan = (("BF16", "tools", 5), ("Q4_K_M", "tools", 5),
            ("BF16", "longctx", 36), ("Q4_K_M", "longctx", 36),
            *((role, "tools", 80) for role in evidence.ROLES[COHORT]))
    roles = []
    for i, (role, pin) in enumerate(PINS.items()):
        local = evidence.K2_REFERENCE if i == 0 else pin
        roles.append({"role": role, "source_bytes": pin[0], "source_sha256": pin[1],
                      "local_bytes": local[0], "local_sha256": local[1],
                      "vram_layers": [29, 29], "bench_full_request": True})
    native_counts = (5, 4, None, None, 79, 79, 76, 59)
    structured_counts = (5, 4, None, None, 79, 79, 76, 60)
    tasks = [{"role": role, "suite": suite, "count": count, "layers": 29,
              "native_json": native, "structured": structured,
              "reference_correct_nonzero": True if suite == "tools" and role == "BF16" else None}
             for (role, suite, count), native, structured in zip(plan, native_counts, structured_counts, strict=True)]
    return {"source_commit": COMPAT_SOURCE, "source_tree": COMPAT_TREE, "model_revision": REVISION,
            "model_repo": REPO, "license": LICENSE, "build": BUILD, "roles": roles, "tasks": tasks,
            "binaries": dict(evidence.K2_BINARIES), "status": "compatibility_only",
            "hardware": {"name": "Tesla T4", "physical_count": 2, "physical_index": 0,
                         "vram_mib": 15360, "driver": "580.178.04", "same_device_verified": True},
            "total_requests": 402, "task_settings": {"context": 32768, "slots": 4, "longctx_workers": 1,
                         "fit": "on", "log_verbosity": 4, "reasoning": "off", "enable_thinking": False},
            "coding_executed": False, "grading_allowed": False, "raw_exported": False}


def compatibility_receipt(path, workspace):
    raw = evidence.strict_read(path, workspace, 16384)
    require((len(raw), evidence.sha(raw)) == evidence.COMPATIBILITY[COHORT], "compatibility receipt differs")
    doc = evidence.strict_json(raw)
    require(evidence.canonical(doc) == raw == evidence.canonical(expected_compatibility()),
            "compatibility receipt invalid")


def artifact_pin(pair):
    return {"bytes": pair[0], "sha256": pair[1]}


def speed(model, role, directory, gpu, pins, deadline):
    values, layers = [], []
    for ctx in runtime.VRAM_CTX:
        runtime.deadline_check(deadline)
        same_hardware(gpu, pins)
        result = llama.measure_vram(model.path(role), directory, ctx, model.server_args)
        require(result["fits"] is True and evidence.number(result["total_mib"], 1, gpu["vram_mib"]),
                "full placement VRAM invalid")
        values.append(result["total_mib"])
        layers.append(attest(directory / f"vram-{ctx}.log"))
    runtime.deadline_check(deadline)
    same_hardware(gpu, pins)
    # Same first benchmark request as the other cohorts, without fallback.
    result = subprocess.run([config.exe("llama-bench"), "-m", str(model.path(role)), "-ngl", "99", "-fa", "1",
                             "-p", "512", "-n", "128", "-r", "3", "-o", "json"],
                            check=True, capture_output=True, timeout=600)
    # Strict UTF-8 JSON stdout only. Stderr metadata diagnostics are not data.
    rows = evidence.strict_json(result.stdout.decode("utf-8"))
    require(type(rows) is list and len(rows) == 2 and
            {(r["n_prompt"], r["n_gen"]) for r in rows} == {(512, 0), (0, 128)}, "throughput rows differ")
    bench = {"ngl": 99}
    for r in rows:
        key = "pp512" if r["n_prompt"] else "tg128"
        require(evidence.number(r["avg_ts"], 0, 1e7) and evidence.number(r["stddev_ts"], 0, 1e7),
                "throughput measurement invalid")
        bench[key] = round(r["avg_ts"], 1)
        bench[key + "_sd"] = round(r["stddev_ts"], 1)
    require(min(bench["pp512"], bench["tg128"]) > 0, "full-placement-request throughput invalid")
    return values, layers, bench


def execute(workspace, compatibility, source_commit, source_tree, budget_minutes=225):
    require(evidence.integer(budget_minutes, 90, 225), "private budget must be 90 to 225 minutes")
    deadline = time.monotonic() + budget_minutes * 60
    workspace = runtime.check_workspace(workspace)
    require(shutil.disk_usage(workspace).free >= MIN_FREE_BYTES, "insufficient private model storage")
    compatibility_receipt(Path(compatibility), workspace)
    runtime.check_source(source_commit, source_tree)
    require(runtime.TASK_CTX == 32768 and runtime.TASK_SLOTS == 4 and runtime.VRAM_CTX == (8192, 32768)
            and os.environ.get("CUDA_VISIBLE_DEVICES") == "0" and gpu_probe.enabled(), "runtime differs")
    items = runtime.check_inputs()
    model = get_model()
    gpu = recipe.selected_gpu()
    require(gpu["name"] == "Tesla T4" and gpu["physical_index"] == 0
            and evidence.integer(gpu["vram_mib"], 14000, 16384), "unexpected selected GPU")
    pins = binaries()
    require(pins == evidence.K2_BINARIES, "compatible executable pins differ")
    same_hardware(gpu, pins)
    directory = workspace / "cohort"
    directory.mkdir(mode=0o700, exist_ok=False)
    provenance = {"gpu": {"name": gpu["name"], "physical_index": 0, "vram_mib": gpu["vram_mib"],
                          "driver": gpu["driver"], "same_device_verified": True},
                  "binaries": pins, "roles": []}
    all_paths, artifacts = [], {}
    source_header = None
    for index, role in enumerate(evidence.ROLES[COHORT]):
        runtime.deadline_check(deadline)
        same_hardware(gpu, pins)
        source_header, src, local = download(model, role, source_header)
        require(src == evidence.K2_PINS[index] and local == (evidence.K2_REFERENCE if index == 0 else src),
                "prior compatible reference or source differs")
        artifacts[role] = local
        require(file_pin(model.path(role)) == local, "artifact changed before task")
        target = directory / f"role-{index}"
        target.mkdir(mode=0o700)
        paths, task_layers, native, correct = runtime.task_paths(
            target / "tasks", model.path(role), model.server_args, model.chat_template_kwargs,
            items, attest, deadline)
        require(task_layers == 29 and native > 0 and (index != 0 or correct > 0),
                "task compatibility differs")
        require(file_pin(model.path(role)) == local, "artifact changed after task")
        vram, vram_layers, bench = speed(model, role, target, gpu, pins, deadline)
        require(file_pin(model.path(role)) == local, "artifact changed after speed probes")
        same_hardware(gpu, pins)
        provenance["roles"].append({"role_id": index, "artifact": artifact_pin(local),
            "source_artifact": artifact_pin(src), "task_layers": task_layers, "native_json": native,
            "vram_mib": vram, "vram_layers": vram_layers, "bench": bench})
        all_paths.append(paths)
    runtime.deadline_check(deadline)
    runtime.check_source(source_commit, source_tree)
    require(runtime.check_inputs() == items, "frozen fixtures changed")
    same_hardware(gpu, pins)
    require(all(file_pin(model.path(role)) == pin for role, pin in artifacts.items()), "final artifact changed")
    raw = evidence.derive_archive(workspace, all_paths, COHORT, source_commit, source_tree, provenance)
    runtime.deadline_check(deadline)
    destination = workspace / "scores.zip"
    runtime.write_private(destination, raw)
    require(evidence.strict_read(destination, workspace, evidence.MAX_ZIP) == raw, "private score bytes differ")
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("--compatibility", required=True, type=Path)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--source-tree", required=True)
    parser.add_argument("--budget-minutes", type=int, default=225)
    parser.add_argument("--fresh-five-suite", action="store_true")
    args = parser.parse_args()
    if not args.fresh_five_suite:
        parser.error("explicit --fresh-five-suite required")
    try:
        require(os.getsid(0) == os.getpid(), "dedicated externally bounded process group required")
        execute(args.workspace, args.compatibility, args.source_commit, args.source_tree, args.budget_minutes)
    except BaseException:
        print("K2-Horizon five-suite ladder failed; no output eligible", flush=True)
        raise SystemExit(1) from None
    print("K2-Horizon five-suite scores privately derived; no output published", flush=True)


if __name__ == "__main__":
    main()
