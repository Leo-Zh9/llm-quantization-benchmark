"""Fresh controlled Qwen3.5-2B five-suite cohort; no coding execution."""
import argparse
import os
import re
import subprocess
import time
from pathlib import Path

from . import config, controlled_recipe as recipe, controlled_smoke as smoke, llama
from . import noncoding_runner as runtime, noncoding_scores as evidence
# Reuse only the compatibility and generation validators. Never call the
# previous six-suite runner, its coding adapters or private raw archive.
from . import controlled_full as reviewed

COHORT = evidence.CONTROLLED
TOOLS = ("llama-server", "llama-imatrix", "llama-quantize", "llama-bench")
require = evidence.require


def pinned_model():
    path = config.MODEL_CONFIGS / f"{recipe.MODEL}.yaml"
    require(Path.cwd() == config.ROOT and not Path(recipe.MODEL).exists()
            and config.MODEL_CONFIGS == config.ROOT / "models"
            and path.resolve(strict=True) == path and path.is_file(), "model config path differs")
    model = config.load_model(str(path))
    require(model.slug == recipe.MODEL and model.repo == "unsloth/Qwen3.5-2B-GGUF"
            and model.revision == recipe.REVISION and model.reference == "BF16"
            and model.quants["BF16"] == "Qwen3.5-2B-BF16.gguf"
            and all(model.quants[q] == f"Qwen3.5-2B-{q}.gguf" for q in recipe.RECIPES.values())
            and model.server_args == ["--reasoning", "off"]
            and model.chat_template_kwargs == {"enable_thinking": False}, "model config differs")
    return model


def binary_pins():
    directory = config.LLAMA_DIR
    require(directory.resolve(strict=True) == directory and directory.is_dir(), "binary directory differs")
    pins = {}
    for name in TOOLS:
        actual = Path(config.exe(name)).resolve(strict=True)
        require(actual.parent == directory and actual.is_file() and os.access(actual, os.X_OK),
                "binary escapes verified directory")
        pins[name] = recipe.sha(actual)
    require(config.llama_build() == recipe.BUILD, "server build differs")
    for name in ("llama-imatrix", "llama-bench"):
        result = subprocess.run([config.exe(name), "--version"], capture_output=True, text=True,
                                check=True, timeout=15)
        recipe.require_build(result.stdout + result.stderr)
    # b13350 quantize emits its version at conversion, verified in every
    # generation log by smoke.validate_generation.
    return pins


def verify_environment(manifest, pins):
    gpu = manifest["gpu"]
    require(gpu["name"] == "Tesla T4" and gpu["physical_index"] == 0
            and evidence.integer(gpu["vram_mib"], 14000, 16384)
            and re.fullmatch(r"GPU-[0-9a-fA-F-]{36}", gpu["uuid"]), "unexpected selected GPU")
    reviewed.verify_environment(manifest)
    require(binary_pins() == pins and all(manifest["tools"][name]["sha256"] == pins[name]
            for name in TOOLS if name != "llama-bench"), "generation binary changed")
    result = subprocess.run([config.exe("llama-server"), "--list-devices"], check=True,
                            capture_output=True, text=True, timeout=30)
    rows = re.findall(r"^\s*CUDA\d+:.*$", result.stdout + result.stderr, re.M)
    require(len(rows) == 1 and re.fullmatch(r"\s*CUDA0: Tesla T4 \([^\r\n]+\)\s*", rows[0]),
            "unexpected CUDA enumeration")


def attest(path):
    log = evidence.strict_read(path, path.parent, 32 * 1024**2).decode("utf-8", errors="replace")
    mark = smoke.offload_evidence(log)
    require(mark == {"status": "full", "offloaded": 25, "total": 25}, "unverified full placement")
    return mark["offloaded"]


def generation_provenance(manifest, model):
    cal = manifest["calibration"]
    counts = {}
    for key, pair in manifest["pair_comparisons"].items():
        recipe.require_payload_contrast(pair)
        changed = pair["changed_tensors_by_type"]
        unquantized = sum(changed.get(kind, 0) for kind in ("F32", "F16", "BF16"))
        counts[key] = {"total_tensors": sum(pair["total_tensors_by_type"].values()),
                       "changed_quantized_tensors": sum(changed.values()) - unquantized,
                       "changed_nonquantized_tensors": unquantized}
    result = {"manifest_sha256": model.manifest_sha256,
              "source_artifact": {k: manifest["source"][k] for k in ("bytes", "sha256")},
              "train_sha256": cal["text_sha256"], "matrix_sha256": cal["matrix_sha256"],
              "chunks": cal["recorded_chunks"], "chunk_size": cal["recorded_chunk_size"],
              "threads": manifest["threads"], "matrix_tensor_count": cal["matrix_tensor_count"],
              "matrix_completion_verified": cal["completion_evidence"] == "matrix metadata and final save log agree",
              "no_reported_coverage_gaps": not cal["coverage_warnings"] and not any(manifest["coverage"].values()),
              "layouts": {key: {field: row[field] for field in ("assignment_sha256", "observed_sha256")}
                          for key, row in manifest["layouts"].items()}, "pair_counts": counts}
    require(result["matrix_completion_verified"] is True and result["no_reported_coverage_gaps"] is True
            and result["chunks"] == 128 and result["chunk_size"] == 512 and result["threads"] == 4
            and result["train_sha256"] == evidence.TRAIN_SHA and result["layouts"] == evidence.CONTROLLED_LAYOUTS
            and (result["source_artifact"]["bytes"], result["source_artifact"]["sha256"]) == evidence.CONTROLLED_SOURCE
            and set(counts) == {"k", "iq"} and all(c["total_tensors"] == 320
                and c["changed_quantized_tensors"] > 0 and c["changed_nonquantized_tensors"] == 0 for c in counts.values()),
            "generation evidence differs")
    return result


def artifact_record(manifest, index, role):
    row = manifest["outputs"][role]
    require(reviewed.expected_layers(manifest, role) == 25
            and row["header"]["bits_per_parameter"] == evidence.CONTROLLED_BITS[index],
            "role layout differs")
    artifact = {"bytes": row["header"]["file_bytes"], "sha256": row["sha256"]}
    evidence.file_pin(artifact)
    require(evidence.digest(row["packed_sha256"]), "invalid packed hash")
    if role == "reference":
        require((artifact["bytes"], artifact["sha256"]) == evidence.CONTROLLED_REFERENCE,
                "derived F16 source differs")
    return {"role_id": index, "artifact": artifact, "packed_sha256": row["packed_sha256"],
            "bits_per_parameter": row["header"]["bits_per_parameter"]}


def execute(workspace, compatibility, source_commit, source_tree, budget_minutes=225):
    require(evidence.integer(budget_minutes, 120, 225), "private budget must be 120 to 225 minutes")
    deadline = time.monotonic() + budget_minutes * 60
    remaining = lambda: runtime.deadline_check(deadline)
    workspace = runtime.check_workspace(workspace)
    compatibility = Path(compatibility)
    raw_prior = evidence.strict_read(compatibility, workspace, 512 * 1024)
    require((len(raw_prior), evidence.sha(raw_prior)) == evidence.COMPATIBILITY[COHORT], "compatibility archive differs")
    prior, prior_manifest = reviewed.read_preflight(compatibility)
    runtime.check_source(source_commit, source_tree)
    items = runtime.check_inputs()
    pinned_model()
    require(not config.MODELS_DIR.exists() and not config.MODELS_DIR.is_symlink(), "unexpected previous model data")
    require(prior["input_sha256"] == evidence.INPUTS and prior["scoring_sha256"] == evidence.SCORERS
            and prior["task_settings"] == {"context": 32768, "slots": 4, "longctx_workers": 1,
                "server_args": ["--reasoning", "off"], "chat_template_kwargs": {"enable_thinking": False},
                "full_offload": True, "log_verbosity": 4}, "frozen compatibility protocol differs")
    reviewed.require_initial_gpu()
    pins = binary_pins()
    directory = workspace / "cohort"
    directory.mkdir(mode=0o700, exist_ok=False)
    root = directory / "generated"
    remaining()
    # Fresh calibration and artifacts; the compatibility archive supplies only
    # prior validation metadata, never model files, outputs or reusable weights.
    recipe.execute(root, budget_minutes=105)
    remaining()
    base, manifest = smoke.validate_generation(root)
    reviewed.compare_generation(manifest, prior_manifest)
    require(manifest["calibration"]["matrix_tensor_count"] == prior_manifest["calibration"]["matrix_tensor_count"],
            "calibration matrix tensor count differs from compatibility")
    model = smoke.LocalModel(base, root, directory / "quality", manifest)
    verify_environment(manifest, pins)
    gpu = manifest["gpu"]
    provenance = {"gpu": {"name": gpu["name"], "physical_index": 0, "vram_mib": gpu["vram_mib"],
                          "driver": gpu["driver"], "same_device_verified": True}, "binaries": pins,
                  "generation": generation_provenance(manifest, model), "roles": []}
    records = [artifact_record(manifest, i, "reference" if label == "reference-repeat" else label)
               for i, label in enumerate(evidence.ROLES[COHORT])]
    for i, j in ((1, 2), (3, 4)):
        require(records[i]["artifact"]["sha256"] != records[j]["artifact"]["sha256"]
                and records[i]["packed_sha256"] != records[j]["packed_sha256"], "calibration artifacts not distinct")
    all_paths = []
    for i, label in enumerate(evidence.ROLES[COHORT]):
        remaining()
        verify_environment(manifest, pins)
        role = "reference" if label == "reference-repeat" else label
        paths, layers, native, correct = runtime.task_paths(directory / f"tasks-{i}", model.path(role),
                model.server_args, model.chat_template_kwargs, items, attest, deadline, full_offload=True)
        require(layers == 25 and (role != "reference" or (native > 0 and correct > 0)),
                "reference native tool compatibility differs")
        model.path(role)
        verify_environment(manifest, pins)
        records[i].update(task_layers=layers, native_json=native)
        all_paths.append(paths)
    # Preserve original controlled experiment order: six fresh task servers,
    # then speed probes for five conditions only (no repeat speed or KL).
    for i, role in enumerate(smoke.FILES):
        remaining()
        verify_environment(manifest, pins)
        target = directory / f"speed-{i}"
        target.mkdir(mode=0o700)
        vram, layers = [], []
        for ctx in runtime.VRAM_CTX:
            remaining()
            value = llama.measure_vram(model.path(role), target, ctx, model.server_args)
            layers.append(attest(target / f"vram-{ctx}.log"))
            require(value["fits"] is True and evidence.number(value["total_mib"], 1, gpu["vram_mib"]),
                    "invalid VRAM probe")
            vram.append(value["total_mib"])
        remaining()
        bench = llama.bench(model.path(role))
        require(bench.get("ngl") == 99 and all(evidence.number(bench.get(k), 0, 1e7) for k in
                ("pp512", "pp512_sd", "tg128", "tg128_sd")) and min(bench["pp512"], bench["tg128"]) > 0,
                "full-placement-request throughput differs")
        records[i].update(vram_mib=vram, vram_layers=layers,
                          bench={k: bench[k] for k in ("ngl", "pp512", "pp512_sd", "tg128", "tg128_sd")})
        model.path(role)
        verify_environment(manifest, pins)
    provenance["roles"] = records
    remaining()
    runtime.check_source(source_commit, source_tree)
    require(runtime.check_inputs() == items, "frozen fixtures changed")
    verify_environment(manifest, pins)
    # LocalModel.path rechecks the generation manifest and full artifact digest.
    for role in smoke.FILES:
        model.path(role)
    raw = evidence.derive_archive(workspace, all_paths, COHORT, source_commit, source_tree, provenance)
    remaining()
    destination = workspace / "scores.zip"
    runtime.write_private(destination, raw)
    require(evidence.strict_read(destination, workspace, evidence.MAX_ZIP) == raw, "private score bytes differ")
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("--compatibility", type=Path, required=True)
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
        print("Controlled five-suite ladder failed; no output eligible", flush=True)
        raise SystemExit(1) from None
    print("Controlled five-suite scores privately derived; no output published", flush=True)


if __name__ == "__main__":
    main()
