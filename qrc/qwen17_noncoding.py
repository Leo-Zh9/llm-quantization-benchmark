"""Fresh Qwen3 1.7B five-suite ladder; raw data stays in private scratch."""
import argparse
import os
import re
import subprocess
import time
from pathlib import Path

from . import config, controlled_recipe as recipe, llama, noncoding_runner as runtime
from . import noncoding_scores as evidence
# Reuse only the pinned model/placement/metric helpers. Do not call the
# six-suite execute(), protocol(), run_tasks(), or any coding adapter.
from . import qwen17_private as reviewed

require = evidence.require
COHORT = evidence.QWEN


def file_pin(path):
    return {"bytes": path.stat().st_size, "sha256": recipe.sha(path)}


def selected_t4():
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "0" and not llama.CPU,
            "physical T4 GPU 0 required")
    gpu = recipe.selected_gpu()
    require(gpu["name"] == "Tesla T4" and gpu["physical_index"] == 0
            and evidence.integer(gpu["vram_mib"], 14000, 16384)
            and re.fullmatch(r"GPU-[0-9a-fA-F-]{36}", gpu["uuid"]), "unexpected selected T4")
    inspect_t4()
    return gpu


def inspect_t4():
    result = subprocess.run([config.exe("llama-server"), "--list-devices"], check=True,
                            capture_output=True, text=True, timeout=30)
    rows = re.findall(r"^\s*CUDA\d+:.*$", result.stdout + result.stderr, re.M)
    require(len(rows) == 1 and re.fullmatch(r"\s*CUDA0: Tesla T4 \([^\r\n]+\)\s*", rows[0]),
            "unexpected CUDA device enumeration")


def load_pinned_model():
    path = config.MODEL_CONFIGS / f"{reviewed.MODEL}.yaml"
    require(config.MODEL_CONFIGS == config.ROOT / "models" and path.resolve(strict=True) == path
            and path.is_file(), "pinned model config path differs")
    model = config.load_model(str(path))
    reviewed.require_model(model)
    expected = config.MODELS_DIR / reviewed.MODEL / reviewed.REVISION
    require(model.slug == reviewed.MODEL and model.dir == expected and model.dir.resolve(strict=False) == expected
            and tuple(model.quants) == evidence.ROLES[COHORT], "model directory differs")
    return model


def bound_binaries():
    directory = config.LLAMA_DIR
    require(directory.resolve(strict=True) == directory and directory.is_dir(), "binary directory differs")
    for name in ("llama-server", "llama-quantize", "llama-perplexity", "llama-bench"):
        path = Path(config.exe(name)).resolve(strict=True)
        require(path.parent == directory and path.is_file() and os.access(path, os.X_OK),
                "binary escapes verified directory")


def verify_environment(gpu, binaries):
    bound_binaries()
    reviewed.verify_environment(gpu, binaries)
    inspect_t4()


def attest(path):
    log = evidence.strict_read(path, path.parent, 32 * 1024**2).decode("utf-8", errors="replace")
    marker = reviewed.full_marker(log)
    return marker["offloaded"]


def execute(workspace, compatibility, source_commit, source_tree, budget_minutes=165):
    require(evidence.integer(budget_minutes, 90, 165), "private budget must be 90 to 165 minutes")
    deadline = time.monotonic() + budget_minutes * 60
    remaining = lambda: runtime.deadline_check(deadline)
    workspace = runtime.check_workspace(workspace)
    compatibility = Path(compatibility)
    prior = evidence.strict_read(compatibility, workspace, 32768)
    require((len(prior), evidence.sha(prior)) == evidence.COMPATIBILITY[COHORT], "compatibility evidence differs")
    reviewed.read_preflight(compatibility)
    runtime.check_source(source_commit, source_tree)
    items = runtime.check_inputs()
    model = load_pinned_model()
    require(not config.MODELS_DIR.exists() and not config.MODELS_DIR.is_symlink(), "unexpected previous model data")
    bound_binaries()
    directory = workspace / "cohort"
    directory.mkdir(mode=0o700, exist_ok=False)
    gpu = selected_t4()
    binaries = reviewed.binary_evidence()
    provenance = {"gpu": {"name": gpu["name"], "physical_index": 0, "vram_mib": gpu["vram_mib"],
                          "driver": gpu["driver"], "same_device_verified": True},
                  "binaries": {name: row["sha256"] for name, row in binaries.items()}, "roles": []}
    all_paths = []
    source_header = None
    logits = None
    base_logits = directory / "reference-logits.bin"
    for index, role in enumerate(evidence.ROLES[COHORT]):
        remaining()
        verify_environment(gpu, binaries)
        source_header, pin = reviewed.download_verified(model, role, source_header)
        artifact = {"bytes": pin["local_bytes"], "sha256": pin["local_sha256"]}
        source = {"bytes": pin["source_bytes"], "sha256": pin["source_sha256"]}
        require((source["bytes"], source["sha256"]) == evidence.QWEN_PINS[index]
                and (artifact["sha256"] != source["sha256"] if index == 0 else artifact == source),
                "model source or conversion differs")
        def check_model():
            reviewed.check_file(model.path(role), artifact["bytes"], artifact["sha256"])
        def check_logits():
            if logits is not None:
                reviewed.check_file(base_logits, logits["bytes"], logits["sha256"])
            else:
                require(index == 0 and not base_logits.exists(), "stale reference logits")
        check_model()
        check_logits()
        remaining()
        target = directory / f"role-{index}"
        target.mkdir(mode=0o700)
        kl = llama.kld(model.path(role), base_logits, target / "kl.log", runtime.KL_CHUNKS, make_base=index == 0)
        reviewed.kld_metrics(kl, index == 0)
        if index == 0:
            logits = file_pin(base_logits)
            evidence.file_pin(logits)
            provenance["reference_logits"] = logits
        check_logits()
        check_model()
        remaining()
        paths, layers, native, correct = runtime.task_paths(target / "tasks", model.path(role),
                model.server_args, model.chat_template_kwargs, items, attest, deadline)
        require(layers == 29 and native > 0 and (index != 0 or correct > 0), "task compatibility differs")
        check_model()
        verify_environment(gpu, binaries)
        vram, vram_layers = [], []
        for ctx in runtime.VRAM_CTX:
            remaining()
            value = llama.measure_vram(model.path(role), target, ctx, model.server_args)
            vram_layers.append(attest(target / f"vram-{ctx}.log"))
            require(value["fits"] is True and evidence.number(value["total_mib"], 1, gpu["vram_mib"]),
                    "invalid VRAM measure")
            vram.append(value["total_mib"])
        remaining()
        bench = llama.bench(model.path(role))
        reviewed.bench_metrics(bench)
        check_model()
        check_logits()
        verify_environment(gpu, binaries)
        provenance["roles"].append({"role_id": index, "artifact": artifact, "source_artifact": source,
            "task_layers": layers, "native_json": native, "vram_mib": vram, "vram_layers": vram_layers,
            "bench": {k: bench[k] for k in ("ngl", "pp512", "pp512_sd", "tg128", "tg128_sd")}, "kl": kl})
        all_paths.append(paths)
    remaining()
    runtime.check_source(source_commit, source_tree)
    require(runtime.check_inputs() == items, "frozen fixtures changed")
    verify_environment(gpu, binaries)
    raw = evidence.derive_archive(workspace, all_paths, COHORT, source_commit, source_tree, provenance)
    remaining()
    destination = workspace / "scores.zip"
    runtime.write_private(destination, raw)
    # Only a verified safe package may be supplied to the parent publisher.
    require(evidence.strict_read(destination, workspace, evidence.MAX_ZIP) == raw, "private score bytes differ")
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("--compatibility", required=True, type=Path)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--source-tree", required=True)
    parser.add_argument("--budget-minutes", type=int, default=165)
    parser.add_argument("--fresh-five-suite", action="store_true")
    args = parser.parse_args()
    if not args.fresh_five_suite:
        parser.error("explicit --fresh-five-suite required")
    try:
        require(os.getsid(0) == os.getpid(), "dedicated externally bounded process group required")
        execute(args.workspace, args.compatibility, args.source_commit, args.source_tree, args.budget_minutes)
    except BaseException:
        # Do not print exception values or tracebacks containing private data.
        print("Five-suite ladder failed; no output eligible", flush=True)
        raise SystemExit(1) from None
    print("Five-suite scores privately derived; no output published", flush=True)


if __name__ == "__main__":
    main()
