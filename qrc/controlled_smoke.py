"""Generate the controlled Qwen recipe and verify compatibility, never grade."""
import argparse
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path
from dataclasses import asdict

from . import config, controlled_recipe as recipe, data, run

COHORT = "qwen3.5-2b-controlled-recipes-v1"
FILES = {"reference": "reference-f16.gguf", "k-none": "k-none.gguf",
         "k-cal": "k-cal.gguf", "iq-none": "iq-none.gguf", "iq-cal": "iq-cal.gguf"}
SOURCE_SHA = "dc11be2ca4519954a3e4b013ef59497b5522209987d67891851113eda89619f1"
SOURCE_BYTES = 3775709216


def require(condition, message):
    if not condition:
        raise ValueError(message)


def regular(root, name):
    """Only allow named immediate children, not links or path escapes."""
    require(Path(name).name == name and name not in (".", ".."), "invalid local filename")
    path = root / name
    require(root.is_dir() and not root.is_symlink() and path.is_file()
            and not path.is_symlink() and path.stat().st_nlink == 1, f"missing or linked local file: {name}")
    return path


class LocalModel(config.Model):
    """Explicit local-only adapter. Never load using a public model YAML."""
    def __init__(self, base, root, results, manifest):
        record = asdict(base)
        record.update(name=base.name + " controlled recipes", slug=COHORT,
                      reference="reference", quants=dict(FILES))
        super().__init__(**record)
        self.root = root
        self.results = results
        self.hashes = {role: (row["sha256"], row["header"]["file_bytes"])
                       for role, row in manifest["outputs"].items()}
        self.manifest_sha256 = recipe.sha(regular(root, "manifest.json"))

    @property
    def local_only(self):
        return True

    @property
    def dir(self):
        return self.root

    def quality_dir(self):
        return self.results / "quality"

    def speed_dir(self, gpu_slug):
        return self.results / "speed" / gpu_slug

    def path(self, quant):
        require(quant in FILES, "unknown controlled recipe role")
        require(recipe.sha(regular(self.root, "manifest.json")) == self.manifest_sha256,
                "generation manifest changed after validation")
        path = regular(self.root, FILES[quant])
        digest, length = self.hashes[quant]
        require(path.stat().st_size == length and recipe.sha(path) == digest,
                f"local GGUF hash/size mismatch: {quant}")
        return path


def validate_generation(root):
    """Recheck materialized files; manifest state alone is not sufficient."""
    base = config.load_model(recipe.MODEL)
    manifest = json.loads(regular(root, "manifest.json").read_text())
    require(manifest["cohort"] == COHORT and manifest["status"] == "headers_verified"
            and manifest["grading_allowed"] is False and manifest["expected_build"] == recipe.BUILD,
            "not a successful generation-only manifest")
    require(base.revision == recipe.REVISION and base.reference == "BF16"
            and base.server_args == ["--reasoning", "off"]
            and base.chat_template_kwargs == {"enable_thinking": False},
            "controlled source or template configuration changed")
    require(manifest["source"] == {"repo": base.repo, "revision": recipe.REVISION,
                                 "filename": base.quants[base.reference], "sha256": SOURCE_SHA,
                                 "bytes": SOURCE_BYTES}, "controlled source fingerprint changed")
    source = regular(root / "source", base.quants[base.reference])
    require(recipe.sha(source) == SOURCE_SHA and source.stat().st_size == SOURCE_BYTES,
            "source bytes differ")
    require(manifest["threads"] == recipe.THREADS and config.llama_build() == recipe.BUILD,
            "controlled build or thread setting differs")
    device = manifest["gpu"]
    require(device["physical_index"] == 0 and os.environ.get("CUDA_VISIBLE_DEVICES") == device["uuid"]
            and device["cuda_visible_devices"] == device["uuid"], "generation GPU selection changed")
    from . import gpu_probe
    if gpu_probe.enabled():
        selected = gpu_probe.actual_selected()
    else:
        selected = subprocess.check_output(["nvidia-smi", "-i", "0",
            "--query-gpu=uuid,pci.bus_id,name,memory.total,driver_version",
            "--format=csv,noheader,nounits"], text=True, timeout=15).strip().split(",")
    require([part.strip() for part in selected] == [device["uuid"], device["pci_bus_id"], device["name"],
            str(device["vram_mib"]), device["driver"]], "physical GPU identity differs")
    require(set(manifest["tools"]) == {"llama-server", "llama-imatrix", "llama-quantize"},
            "unexpected generation tools")
    evidence = {"llama-server": ["llama-server-version.log"],
                "llama-imatrix": ["llama-imatrix-version.log"],
                "llama-quantize": [role + ".log" for role in FILES]}
    for name, row in manifest["tools"].items():
        path = Path(config.exe(name)).resolve(strict=True)
        require(str(path) == row["path"] and recipe.sha(path) == row["sha256"]
                and row["build"] == recipe.BUILD and row["build_evidence"] == evidence[name],
                "generation binary or build evidence changed")
        for log in row["build_evidence"]:
            recipe.require_build(regular(root, log).read_text(errors="replace"))
    cal = manifest["calibration"]
    train = regular(root, "wiki.train.raw")
    recipe.require_train(train)
    matrix = regular(root, "calibration.gguf")
    require(cal["text_sha256"] == recipe.TRAIN_SHA and cal["matrix_sha256"] == recipe.sha(matrix)
            and cal["source"] == data.SOURCES["wikitext"] and cal["member"] == recipe.TRAIN_MEMBER,
            "calibration provenance differs")
    observed_matrix, complete = recipe.verify_matrix(recipe.local_header(matrix),
        regular(root, "imatrix.log").read_text(errors="replace"), matrix)
    require(complete and not observed_matrix["coverage_warnings"]
            and all(cal.get(k) == v for k, v in observed_matrix.items()), "calibration evidence differs")
    require(set(manifest["outputs"]) == set(FILES) and set(manifest["layouts"]) == set(recipe.RECIPES)
            and set(manifest["coverage"]) == {"k-cal", "iq-cal"}, "controlled roles differ")
    source_header = recipe.local_header(source)
    layouts = {}
    for key, quant in recipe.RECIPES.items():
        row = manifest["layouts"][key]
        observed = regular(root, key + "-observed.json")
        assignment = regular(root, key + "-layout.txt")
        layout = json.loads(observed.read_text())
        require(row["observed_variant"] == quant and recipe.sha(observed) == row["observed_sha256"]
                and recipe.sha(assignment) == row["assignment_sha256"]
                and assignment.read_text() == recipe.assignment(layout), "tensor assignment differs")
        recipe.require_shapes(source_header, layout)
        layouts[key] = layout
    for role, name in FILES.items():
        row = manifest["outputs"][role]
        path = regular(root, name)
        header = recipe.local_header(path)
        require(row["path"] == name and recipe.sha(path) == row["sha256"]
                and row["header"] == header, f"{role}: generated file fingerprint differs")
        hashes = recipe.payload_hashes(path, header)
        require(hashes == row["tensor_sha256"] and recipe.packed_sha(hashes) == row["packed_sha256"],
                f"{role}: payload fingerprints differ")
        recipe.require_shapes(source_header, header)
        if role == "reference":
            require({kind for _, kind in recipe.tensor_map(header).values()} <= {"F16", "F32"},
                    "reference precision differs")
        else:
            key, suffix = role.split("-")
            calibrated = suffix == "cal"
            recipe.verify_output(layouts[key], header, calibrated)
            if calibrated:
                warnings = recipe.coverage_warnings(regular(root, role + ".log").read_text(errors="replace"))
                require(not warnings and not manifest["coverage"][role], "missing calibration coverage")
    for key, header in layouts.items():
        pair = recipe.compare_payloads(header, manifest["outputs"][key + "-none"]["tensor_sha256"],
                                      manifest["outputs"][key + "-cal"]["tensor_sha256"])
        recipe.require_payload_contrast(pair)
        require(pair == manifest["pair_comparisons"][key], "calibration pair differs")
    return base, manifest


def offload_evidence(log_text):
    """Return only numeric load evidence, not task server log content."""
    counts = {tuple(map(int, pair)) for pair in
              re.findall(r"(?m)^(?:[0-9]+\.[0-9]{2}\.[0-9]{3}\.[0-9]{3} )?(?:I )?"
                         r"load_tensors: offloaded (\d+)/(\d+) layers to GPU[ \t]*$", log_text)}
    if len(counts) != 1:
        return {"status": "missing" if not counts else "ambiguous",
                "offloaded": None, "total": None}
    offloaded, total = counts.pop()
    status = ("full" if offloaded == total and total > 0 else
              "partial" if 0 <= offloaded < total else "invalid")
    return {"status": status, "offloaded": offloaded, "total": total}


def smoke(directory, budget_minutes=90):
    root = directory / "generated"
    results = directory / "smoke"
    # Nothing in a prior run can satisfy the cache or generation checks.
    directory.mkdir(exist_ok=False)
    recipe.execute(root, budget_minutes)
    base, manifest = validate_generation(root)
    model = LocalModel(base, root, results, manifest)
    results.mkdir(exist_ok=False)
    protocol = {"input_sha256": run.input_fingerprints(),
                "scoring_sha256": {name: hashlib.sha256(Path(run.__file__).with_name(name).read_bytes()).hexdigest()
                                   for name in ("suites.py", "ifeval.py", "client.py")},
                "task_settings": {"context": run.TASK_CTX, "slots": run.TASK_SLOTS,
                                  "longctx_workers": 1, "server_args": model.server_args,
                                  "chat_template_kwargs": model.chat_template_kwargs,
                                  "full_offload": True, "log_verbosity": 4}}
    summary = {"cohort": COHORT, "generation_manifest_sha256": model.manifest_sha256,
               "status": "running", "grading_allowed": False, "gpu": manifest["gpu"],
               "build": recipe.BUILD, **protocol, "roles": {}}
    def save():
        (directory / "smoke-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    save()
    try:
        for role in FILES:
            suites = ["tools", "longctx"] if role == model.reference else ["tools"]
            # run_tasks calls model.path, so the exact local bytes are checked at server startup.
            row = {"file_sha256": model.hashes[role][0]}
            summary["roles"][role] = row
            def capture_startup(log_path):
                try:
                    log = regular(results / "logs", log_path.name).read_text(errors="replace")
                except (OSError, ValueError):
                    log = ""
                evidence = offload_evidence(log)
                row["offload"] = evidence
                row["layers_on_gpu"] = (f"{evidence['offloaded']}/{evidence['total']}"
                                        if evidence["offloaded"] is not None else None)
                save()

            def attest_ready(log_path):
                # The pinned loader's marker must be present before any task
                # prompt or response can enter the log.
                capture_startup(log_path)
                require(row["offload"]["status"] == "full",
                        f"{role}: incomplete or unverified task offload")

            try:
                run.run_tasks(model, role, results, suites, full_offload=True, on_ready=attest_ready)
            finally:
                if "offload" not in row:
                    # Loading failed before readiness; no tasks could have run.
                    capture_startup(results / "logs" / (role + "-server.log"))
            require(row["offload"]["status"] == "full", f"{role}: incomplete or unverified task offload")
            stats = {}
            for suite in suites:
                path = results / "items" / role / (suite + ".jsonl")
                require(run._suite_complete(path, suite, None), f"{role}/{suite}: incomplete or error")
                rows = [json.loads(line) for line in path.read_text().splitlines()]
                expected = 80 if suite == "tools" else 36
                require(len(rows) == expected, f"{role}/{suite}: frozen item count changed")
                stats[suite] = {"n": len(rows), "correct": sum(row["ok"] for row in rows),
                                "structured_calls": sum(bool(row.get("tool_calls")) for row in rows)}
            require(role != model.reference or (stats["tools"]["structured_calls"] > 0
                                                  and stats["tools"]["correct"] > 0),
                    "reference emitted no usable native tool calls")
            # Check again after every server run, not just at process startup.
            model.path(role)
            row.update(stats)
            save()
        summary["status"] = "compatibility_verified"
    except Exception:
        summary["status"] = "failed"
        raise
    finally:
        save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--generate-and-smoke", action="store_true")
    parser.add_argument("--budget-minutes", type=int, default=90, choices=range(90, 111))
    args = parser.parse_args()
    if not args.generate_and_smoke:
        parser.error("explicit --generate-and-smoke required; no full grading")
    smoke(args.directory.resolve(), args.budget_minutes)


if __name__ == "__main__":
    main()
