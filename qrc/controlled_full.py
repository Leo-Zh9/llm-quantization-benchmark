"""Run the frozen controlled-recipe cohort, separate from public artifact ladders."""
import argparse
import hashlib
import json
import math
import os
import random
import subprocess
import time
import zipfile
from pathlib import Path

from . import controlled_recipe as recipe, controlled_smoke as smoke, controlled_coding as coding, llama, run, scores

COHORT = "qwen3.5-2b-controlled-quality-v1"
ROLES = (*smoke.FILES, "reference-repeat")
SUITES = tuple(scores.SUITES)
COUNTS = dict(zip(SUITES, scores.COUNTS))
DRAWS = 2000
SEED = 1234
# The independently inspected compatibility-only archive is a prerequisite,
# never a source of graded outcomes or reusable generated models.
PREFLIGHT_SHA = "d3e2281793c06cafcefc5b4b7bc0096dcfd9fd749ace0fc7717a7c3d17cdd90a"
PREFLIGHT_BYTES = 417677
PREFLIGHT_SUMMARY_SHA = "01d852611264655a9763ac056bf3dab707e0a929209c3674fad14428a8741b6f"
PREFLIGHT_MANIFEST_SHA = "56aeaa4d2479d31290a6c4ef321ea9cb8b32c0cbd1470385108eafc47aa449f2"
GENERATION_FILES = ("manifest.json", "reference.log", "imatrix.log",
                    "llama-imatrix-version.log", "llama-server-version.log",
                    "k-layout.txt", "iq-layout.txt", "k-observed.json", "iq-observed.json",
                    "k-none.log", "k-cal.log", "iq-none.log", "iq-cal.log")
require = smoke.require


def expected_layers(manifest, role):
    source = manifest["headers_before_validation"]["source"]["metadata"]
    target = manifest["outputs"][role]["header"]["metadata"]
    n = source.get("qwen35.block_count")
    require(type(n) is int and n > 0 and target.get("qwen35.block_count") == n,
            "invalid or inconsistent model block count")
    return n + 1  # b13350 load_tensors includes the output layer.


def protocol(model):
    return {"input_sha256": run.input_fingerprints(),
            "scoring_sha256": {name: recipe.sha(Path(run.__file__).with_name(name))
                               for name in ("suites.py", "ifeval.py", "client.py")},
            "task_settings": {"context": run.TASK_CTX, "slots": run.TASK_SLOTS,
                              "longctx_workers": 1, "server_args": model.server_args,
                              "chat_template_kwargs": model.chat_template_kwargs,
                              "full_offload": True, "log_verbosity": 4}}


def read_preflight(archive):
    require(archive.is_file() and archive.stat().st_size == PREFLIGHT_BYTES
            and recipe.sha(archive) == PREFLIGHT_SHA, "unverified compatibility archive")
    with zipfile.ZipFile(archive) as z:
        summaries = z.read("smoke-summary.json")
        manifest_bytes = z.read("generated/manifest.json")
    require(hashlib.sha256(summaries).hexdigest() == PREFLIGHT_SUMMARY_SHA
            and hashlib.sha256(manifest_bytes).hexdigest() == PREFLIGHT_MANIFEST_SHA,
            "compatibility evidence differs")
    prior, manifest = json.loads(summaries), json.loads(manifest_bytes)
    require(prior["status"] == "compatibility_verified" and prior["grading_allowed"] is False
            and manifest["status"] == "headers_verified" and manifest["grading_allowed"] is False
            and prior["generation_manifest_sha256"] == PREFLIGHT_MANIFEST_SHA
            and prior["cohort"] == manifest["cohort"] == smoke.COHORT
            and prior["build"] == manifest["expected_build"] == recipe.BUILD,
            "compatibility status differs")
    require(set(prior["roles"]) == set(smoke.FILES), "compatibility roles differ")
    for role, row in prior["roles"].items():
        n = expected_layers(manifest, role)
        require(row["offload"] == {"status": "full", "offloaded": n, "total": n}
                and row["file_sha256"] == manifest["outputs"][role]["sha256"]
                and row["tools"]["n"] == COUNTS["tools"],
                "compatibility role evidence differs")
    require(prior["roles"]["reference"]["tools"]["correct"] > 0
            and prior["roles"]["reference"]["tools"]["structured_calls"] > 0
            and prior["roles"]["reference"]["longctx"]["n"] == COUNTS["longctx"],
            "compatibility reference evidence differs")
    return prior, manifest


def compare_generation(manifest, prior):
    """Compare frozen recipe provenance, not fresh GPU/matrix output identity."""
    require(manifest["source"] == prior["source"]
            and manifest["layouts"] == prior["layouts"]
            and manifest["threads"] == prior["threads"]
            and manifest["expected_build"] == prior["expected_build"],
            "generation recipe differs from compatibility")
    require(manifest["outputs"]["reference"]["sha256"] == prior["outputs"]["reference"]["sha256"],
            "fresh F16 reference differs from compatibility")
    for key in ("source", "member", "text_sha256", "recorded_chunks", "recorded_chunk_size"):
        require(manifest["calibration"][key] == prior["calibration"][key],
                "calibration provenance differs from compatibility")
    for role in smoke.FILES:
        current = manifest["outputs"][role]["header"]
        old = prior["outputs"][role]["header"]
        require(recipe.tensor_map(current) == recipe.tensor_map(old)
                and current["bits_per_parameter"] == old["bits_per_parameter"]
                and expected_layers(manifest, role) == expected_layers(prior, role),
                "fresh tensor allocation differs from compatibility")
    # A fresh matrix is collected and recorded on the actual run's GPU; its
    # hash is not assumed equal across separate executions or GPU UUIDs.


def outcome_path(root, label, suite):
    role = "reference" if label == "reference-repeat" else label
    return root / "quality" / label / "items" / role / f"{suite}.jsonl"


def read_run(root, label, suite):
    path = outcome_path(root, label, suite)
    require(run._suite_complete(path, suite, None), f"{label}/{suite}: invalid outcome rows")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    require(len(rows) == COUNTS[suite], f"{suite}: frozen item count differs")
    return rows


def mean(values):
    return sum(values) / len(values)


def macro(values):
    return mean([mean(values[suite]) for suite in SUITES])


def contrast_values(outcomes):
    """Paired item deltas in fixed direction: IQ calibration effect minus K."""
    result = {key: {} for key in ("k_cal_minus_none", "iq_cal_minus_none", "iq_minus_k_interaction",
                                  "reference_repeat_minus_reference")}
    for suite in SUITES:
        k = [b - a for a, b in zip(outcomes["k-none"][suite], outcomes["k-cal"][suite])]
        iq = [b - a for a, b in zip(outcomes["iq-none"][suite], outcomes["iq-cal"][suite])]
        repeat = [b - a for a, b in zip(outcomes["reference"][suite], outcomes["reference-repeat"][suite])]
        for key, values in zip(result, (k, iq, [b - a for a, b in zip(k, iq)], repeat)):
            result[key][suite] = values
    return result


def analyze(outcomes):
    require(set(outcomes) == set(ROLES), "incomplete controlled cohort")
    for label, suites in outcomes.items():
        require(set(suites) == set(SUITES), f"{label}: incomplete suites")
        for suite, values in suites.items():
            require(len(values) == COUNTS[suite] and all(type(x) is bool for x in values),
                    f"{label}/{suite}: invalid score vector")
    contrasts = contrast_values(outcomes)
    rng = random.Random(SEED)
    draws = {key: {suite: [] for suite in (*SUITES, "macro")} for key in contrasts}
    # Stratify by frozen suite; the SAME sampled item indices are used for
    # every condition and contrast in each draw. No model/role resampling.
    for _ in range(DRAWS):
        indices = {suite: [rng.randrange(COUNTS[suite]) for _ in range(COUNTS[suite])]
                   for suite in SUITES}
        for key, values in contrasts.items():
            sampled = {suite: mean([values[suite][i] for i in indices[suite]]) for suite in SUITES}
            for suite, value in sampled.items():
                draws[key][suite].append(value)
            draws[key]["macro"].append(mean(list(sampled.values())))
    def interval(values):
        ordered = sorted(values)
        return [100 * ordered[math.floor((len(ordered) - 1) * .025)],
                100 * ordered[math.ceil((len(ordered) - 1) * .975)]]
    result = {"units": "percentage points", "macro_weighting": "equal per suite",
              "bootstrap": {"draws": DRAWS, "seed": SEED, "method": "paired suite-stratified percentile 95%"},
              "contrasts": {}, "conditions": {}}
    for key, values in contrasts.items():
        result["contrasts"][key] = {"macro_pp": 100 * macro(values), "macro_interval_pp": interval(draws[key]["macro"]),
            "suite_pp": {suite: 100 * mean(x) for suite, x in values.items()},
            "suite_interval_pp": {suite: interval(draws[key][suite]) for suite in SUITES}}
    for key in ("k_cal_minus_none", "iq_cal_minus_none", "reference_repeat_minus_reference"):
        values = contrasts[key]
        result["contrasts"][key]["paired_counts"] = {
            suite: {"gained": sum(x == 1 for x in delta), "lost": sum(x == -1 for x in delta),
                    "discordant": sum(x != 0 for x in delta)} for suite, delta in values.items()}
    reference = outcomes["reference"]
    for label, values in outcomes.items():
        stats = {}
        for suite, scores_ in values.items():
            pairs = list(zip(reference[suite], scores_))
            stats[suite] = {"n": len(pairs), "correct": sum(scores_),
                "lost_reference_passes": sum(a and not b for a, b in pairs),
                "gained_reference_passes": sum(not a and b for a, b in pairs),
                "discordant": sum(a != b for a, b in pairs)}
        result["conditions"][label] = {"macro_accuracy_pct": 100 * macro(values), "suites": stats,
            "total": {key: sum(row[key] for row in stats.values()) for key in
                      ("n", "correct", "lost_reference_passes", "gained_reference_passes", "discordant")}}
    return result


def verify_environment(manifest):
    gpu = manifest["gpu"]
    require(gpu["name"] == "Tesla T4" and gpu["physical_index"] == 0
            and os.environ.get("CUDA_VISIBLE_DEVICES") == gpu["uuid"], "selected GPU differs")
    from . import gpu_probe
    if gpu_probe.enabled():
        actual = gpu_probe.actual_selected()
    else:
        actual = subprocess.check_output(["nvidia-smi", "-i", "0",
            "--query-gpu=uuid,pci.bus_id,name,memory.total,driver_version",
            "--format=csv,noheader,nounits"], text=True, timeout=15).strip().split(",")
    require([part.strip() for part in actual] == [gpu["uuid"], gpu["pci_bus_id"],
            gpu["name"], str(gpu["vram_mib"]), gpu["driver"]], "physical GPU identity changed")
    require(smoke.config.llama_build() == recipe.BUILD, "task server build changed")
    server = Path(smoke.config.exe("llama-server")).resolve(strict=True)
    require(str(server) == manifest["tools"]["llama-server"]["path"]
            and recipe.sha(server) == manifest["tools"]["llama-server"]["sha256"],
            "task server binary changed")


def bench_provenance(manifest):
    bench = Path(smoke.config.exe("llama-bench")).resolve(strict=True)
    require(str(bench.parent) == str(Path(manifest["tools"]["llama-server"]["path"]).parent),
            "bench binary is outside the verified build directory")
    version = subprocess.run([str(bench), "--version"], capture_output=True, text=True,
                             check=True, timeout=15)
    recipe.require_build(version.stdout + version.stderr)
    return {"path": str(bench), "sha256": recipe.sha(bench), "build": recipe.BUILD}


def require_initial_gpu():
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "0" and not llama.CPU
            and smoke.config.gpu()["name"] == "Tesla T4",
            "controlled grading requires physical Tesla T4 GPU 0")


def execute(directory, compatibility, budget_minutes=225):
    require(120 <= budget_minutes <= 240, "controlled grading budget must be 120 to 240 minutes")
    deadline = time.monotonic() + budget_minutes * 60
    prior, prior_manifest = read_preflight(compatibility)
    model_config = smoke.config.load_model(recipe.MODEL)
    frozen_protocol = protocol(model_config)
    require(all(prior[key] == value for key, value in frozen_protocol.items()),
            "frozen grading protocol differs from compatibility")
    require(tuple(run.SUITES) == SUITES and all(len(run.load(s)) == COUNTS[s] for s in SUITES),
            "frozen task order/count differs")
    require_initial_gpu()
    directory.mkdir(exist_ok=False)
    root = directory / "generated"
    summary = {"cohort": COHORT, "status": "running", "private_only": True,
               "compatibility_archive_sha256": PREFLIGHT_SHA, "build": recipe.BUILD,
               "model_revision": recipe.REVISION, "role_order": list(ROLES),
               "condition_outcomes": 5 * sum(COUNTS.values()), "repeat_outcomes": sum(COUNTS.values()),
               "total_task_requests": len(ROLES) * sum(COUNTS.values()),
               "budget_minutes": budget_minutes, **frozen_protocol, "roles": {}}
    def save():
        (directory / "full-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    def remaining():
        require(time.monotonic() < deadline, "controlled grading budget exhausted")
    save()
    original_coding = run.SUITES["coding"]
    try:
        # Probe actual kernel enforcement and canonical solutions before any
        # model download, calibration, server start or generated-code scoring.
        summary["coding_isolation"] = coding.preflight(original_coding[1], run.load("coding"),
            smoke.data.get(smoke.data.SOURCES["humaneval"]))
        run.SUITES["coding"] = (original_coding[0], coding.constrained_score(original_coding[1]))
        save()
        recipe.execute(root, budget_minutes=105)
        base, manifest = smoke.validate_generation(root)
        compare_generation(manifest, prior_manifest)
        model = smoke.LocalModel(base, root, directory / "quality", manifest)
        bench_info = bench_provenance(manifest)
        summary.update(generation_manifest_sha256=model.manifest_sha256, gpu=manifest["gpu"],
                       bench_binary=bench_info)
        save()
        all_outcomes = {}
        for label in ROLES:
            remaining()
            verify_environment(manifest)
            role = "reference" if label == "reference-repeat" else label
            n_layers = expected_layers(manifest, role)
            phase = directory / "quality" / label
            record = {"generated_role": role, "file_sha256": model.hashes[role][0]}
            summary["roles"][label] = record
            def capture(log_path):
                try:
                    log = smoke.regular(phase / "logs", log_path.name).read_text(errors="replace")
                except (OSError, ValueError):
                    log = ""
                record["offload"] = smoke.offload_evidence(log)
                save()
            def attest(log_path):
                capture(log_path)
                require(record["offload"] == {"status": "full", "offloaded": n_layers, "total": n_layers},
                        f"{label}: incomplete or unverified task offload")
            def after_suite(_name, _result):
                remaining()
            try:
                # Every call starts/stops a fresh server, including the distinct
                # reference replay. The same exact F16 bytes are checked twice.
                run.run_tasks(model, role, phase, list(SUITES), full_offload=True,
                              on_ready=attest, on_suite=after_suite)
            finally:
                if "offload" not in record:
                    capture(phase / "logs" / (role + "-server.log"))
            require(record["offload"] == {"status": "full", "offloaded": n_layers, "total": n_layers},
                    f"{label}: unavailable task offload")
            data = {suite: read_run(directory, label, suite) for suite in SUITES}
            all_outcomes[label] = {suite: [row["ok"] for row in rows] for suite, rows in data.items()}
            record["suites"] = {suite: {"n": len(rows), "correct": sum(row["ok"] for row in rows),
                "sha256": recipe.sha(outcome_path(directory, label, suite))} for suite, rows in data.items()}
            if role == "reference":
                require(record["suites"]["tools"]["correct"] > 0 and
                        any(row.get("tool_calls") for row in data["tools"]), "reference native tool failure")
            model.path(role)
            save()
        # Keep measurement probes separate from the task-placement attestation.
        for role in smoke.FILES:
            remaining()
            verify_environment(manifest)
            expected = expected_layers(manifest, role)
            directory_ = directory / "speed" / role
            speed = {}
            for ctx in run.VRAM_CTX:
                remaining()
                measured = llama.measure_vram(model.path(role), directory_, ctx, model.server_args)
                evidence = smoke.offload_evidence(smoke.regular(directory_, f"vram-{ctx}.log").read_text(errors="replace"))
                require(measured["fits"] and measured["total_mib"] > 0
                        and evidence == {"status": "full", "offloaded": expected, "total": expected},
                        f"{role}: incomplete or unverified VRAM load")
                speed[str(ctx)] = {"total_mib": measured["total_mib"], "offload": evidence}
            remaining()
            require(bench_provenance(manifest) == bench_info, "bench binary changed")
            bench = llama.bench(model.path(role))
            require(bench["ngl"] == 99 and all(math.isfinite(bench[k]) and bench[k] > 0 for k in ("pp512", "tg128")),
                    f"{role}: full-placement-request bench failed")
            summary["roles"][role]["speed"] = {"vram": speed, "bench": bench}
            model.path(role)
            save()
        remaining()
        require(protocol(model) == frozen_protocol, "grading protocol changed during execution")
        verify_environment(manifest)
        summary["analysis"] = analyze(all_outcomes)
        summary["status"] = "complete"
    except Exception:
        summary["status"] = "failed"
        raise
    finally:
        run.SUITES["coding"] = original_coding
        save()
    return summary


def private_archive(root, target):
    """Whitelisted private audit package; no model bytes or task/server logs."""
    summary = json.loads(smoke.regular(root, "full-summary.json").read_text())
    require(summary["cohort"] == COHORT and summary["status"] == "complete"
            and summary["private_only"] is True and set(summary["roles"]) == set(ROLES),
            "only a complete private cohort can be archived")
    manifest = smoke.regular(root / "generated", "manifest.json")
    require(recipe.sha(manifest) == summary["generation_manifest_sha256"], "generation manifest changed")
    files = [root / "full-summary.json", *(root / "generated" / name for name in GENERATION_FILES)]
    for role in ROLES:
        for suite in SUITES:
            path = outcome_path(root, role, suite)
            require(recipe.sha(path) == summary["roles"][role]["suites"][suite]["sha256"],
                    "private outcome data changed")
            read_run(root, role, suite)
            files.append(path)
    for path in files:
        require(path.resolve() == path.absolute() and path.is_relative_to(root)
                and smoke.regular(path.parent, path.name) == path, "unsafe private archive member")
    require(not target.exists() and not target.is_symlink() and target.parent.resolve() == target.parent.absolute()
            and not target.is_relative_to(root),
            "archive must be a fresh path outside the run directory")
    stream = os.fdopen(os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb")
    try:
        with stream, zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in files:
                archive.write(path, path.relative_to(root).as_posix())
    except Exception:
        target.unlink(missing_ok=True)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--compatibility", required=True, type=Path)
    parser.add_argument("--private-archive", required=True, type=Path)
    parser.add_argument("--budget-minutes", default=225, type=int, choices=range(120, 241))
    parser.add_argument("--generate-and-grade-private", action="store_true")
    args = parser.parse_args()
    if not args.generate_and_grade_private:
        parser.error("explicit --generate-and-grade-private required; no public publication")
    try:
        execute(args.directory.resolve(), args.compatibility.resolve(), args.budget_minutes)
        private_archive(args.directory.resolve(), args.private_archive.absolute())
    except Exception as exc:
        # In a private notebook, raw model responses and task logs must not
        # escape through exception messages either.
        print(f"Controlled grading failed: {type(exc).__name__}", flush=True)
        raise SystemExit(1) from None
    print("Controlled private audit archive ready; not published.", flush=True)


if __name__ == "__main__":
    main()
