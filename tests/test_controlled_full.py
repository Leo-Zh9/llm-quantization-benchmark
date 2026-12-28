import json
from pathlib import Path
from types import SimpleNamespace
import zipfile

import pytest
from qrc import controlled_full as full, controlled_smoke as smoke, controlled_recipe as recipe, run, llama


def vector(value):
    return {suite: [value] * count for suite, count in full.COUNTS.items()}


def test_fixed_paired_contrasts_and_repeat():
    outcomes = {role: vector(False) for role in full.ROLES}
    outcomes["reference"] = vector(True)
    outcomes["k-cal"] = vector(True)
    outcomes["iq-none"] = vector(True)
    outcomes["reference-repeat"]["tools"][0] = True
    actual = full.analyze(outcomes)
    assert actual == full.analyze(outcomes)
    assert actual["contrasts"]["k_cal_minus_none"]["macro_pp"] == 100
    assert actual["contrasts"]["iq_cal_minus_none"]["macro_pp"] == -100
    assert actual["contrasts"]["iq_minus_k_interaction"]["macro_interval_pp"] == [-200, -200]
    assert actual["contrasts"]["k_cal_minus_none"]["suite_interval_pp"]["math"] == [100, 100]
    assert actual["conditions"]["reference-repeat"]["suites"]["tools"] == {
        "n": 80, "correct": 1, "lost_reference_passes": 79, "gained_reference_passes": 0, "discordant": 79}
    assert actual["conditions"]["k-none"]["macro_accuracy_pct"] == 0
    assert actual["conditions"]["reference"]["macro_accuracy_pct"] == 100


@pytest.mark.parametrize("failure", ["count", "nonbool", "missing"])
def test_incomplete_outcomes_rejected(failure):
    outcomes = {role: vector(True) for role in full.ROLES}
    if failure == "count":
        outcomes["reference"]["tools"].pop()
    elif failure == "nonbool":
        outcomes["reference"]["tools"][0] = 1
    else:
        del outcomes["reference-repeat"]
    with pytest.raises(ValueError):
        full.analyze(outcomes)


def test_unverified_preflight_refused(tmp_path):
    p = tmp_path / "wrong.zip"
    p.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="unverified compatibility archive"):
        full.read_preflight(p)


def header(n=24):
    return {"metadata": {"qwen35.block_count": n}, "bits_per_parameter": 4,
            "tensors": [{"name": "weight", "dims": [4], "type": "Q4_K"}]}


def manifest():
    return {"headers_before_validation": {"source": header()}, "outputs": {
        role: {"header": header(), "sha256": "refhash" if role == "reference" else role}
        for role in smoke.FILES}, "source": {}, "layouts": {}, "threads": 4,
        "expected_build": recipe.BUILD, "calibration": {"source": "a", "member": "b",
            "text_sha256": "c", "recorded_chunks": 128, "recorded_chunk_size": 512,
            "matrix_sha256": "old"}, "gpu": {"uuid": "GPU-test"}}


def test_generation_match_fresh_matrix_and_refusal():
    from copy import deepcopy
    old = manifest()
    new = deepcopy(old)
    new["calibration"]["matrix_sha256"] = "different"
    full.compare_generation(new, old)
    new["outputs"]["reference"]["sha256"] = "wrong"
    with pytest.raises(ValueError, match="F16 reference"):
        full.compare_generation(new, old)
    new = deepcopy(old)
    new["outputs"]["k-cal"]["header"]["metadata"]["qwen35.block_count"] = 23
    with pytest.raises(ValueError, match="block count"):
        full.compare_generation(new, old)


@pytest.mark.parametrize("failure", [None, "partial", "missing", "wrong-total", "bad-id",
                                    "zero-tools", "speed-partial", "bench-under", "changed-matrix"])
def test_full_fresh_cohort_and_private_archive(tmp_path, monkeypatch, failure):
    prior_manifest = manifest()
    current = manifest()
    current["calibration"]["matrix_sha256"] = "new"
    base = smoke.config.load_model(recipe.MODEL)
    proto = {"input_sha256": {"all": "test"}, "scoring_sha256": {},
             "task_settings": {"context": 32768}}
    monkeypatch.setattr(full, "read_preflight", lambda path: (proto, prior_manifest))
    monkeypatch.setattr(full, "protocol", lambda model: proto)
    monkeypatch.setattr(full, "verify_environment", lambda m: None)
    monkeypatch.setattr(full, "require_initial_gpu", lambda: None)
    monkeypatch.setattr(full.coding, "preflight", lambda *a: {"version": "mock"})
    monkeypatch.setattr(smoke.data, "get", lambda *a: b"mock")
    monkeypatch.setattr(full, "bench_provenance", lambda m: {"build": recipe.BUILD})
    calls = []
    def generate(root, budget_minutes):
        assert budget_minutes == 105
        root.mkdir(exist_ok=False)
        for name in full.GENERATION_FILES:
            (root / name).write_text(json.dumps(current) if name == "manifest.json" else name)
        (root / "excluded.gguf").write_text("NEVER ARCHIVE")
    monkeypatch.setattr(recipe, "execute", generate)
    monkeypatch.setattr(smoke, "validate_generation", lambda root: (base, current))
    def model(_base, root, _results, m):
        return SimpleNamespace(manifest_sha256=recipe.sha(root / "manifest.json"),
            hashes={r: (m["outputs"][r]["sha256"], 1) for r in smoke.FILES},
            path=lambda role: root / (role + ".gguf"), server_args=base.server_args)
    monkeypatch.setattr(smoke, "LocalModel", model)
    if failure == "changed-matrix":
        current["calibration"]["text_sha256"] = "wrong"
    def tasks(model, role, phase, suites, *, full_offload, on_ready, on_suite):
        assert full_offload and tuple(suites) == full.SUITES
        path = phase / "logs" / f"{role}-server.log"
        path.parent.mkdir(parents=True)
        path.write_text({"partial": "load_tensors: offloaded 24/25 layers to GPU",
                         "missing": "response: offloaded 25/25 layers to GPU",
                         "wrong-total": "load_tensors: offloaded 29/29 layers to GPU"
                         }.get(failure, "load_tensors: offloaded 25/25 layers to GPU"))
        on_ready(path)
        calls.append((role, phase.name))
        for suite in suites:
            out = phase / "items" / role / f"{suite}.jsonl"
            out.parent.mkdir(parents=True, exist_ok=True)
            rows = [{"id": str(it.get("id") or it.get("task_id") or it.get("key")),
                     "content": "private-response", "ok": failure != "zero-tools",
                     "tool_calls": [{"name": "private-tool", "arguments": {}}]}
                    for it in run.load(suite)]
            if failure == "bad-id":
                rows[0]["id"] = "bad"
            out.write_text("\n".join(json.dumps(r) for r in rows))
            on_suite(suite, {})
    monkeypatch.setattr(run, "run_tasks", tasks)
    def vram(path, out, ctx, extra):
        out.mkdir(parents=True, exist_ok=True)
        (out / f"vram-{ctx}.log").write_text("load_tensors: offloaded 24/25 layers to GPU" if
             failure == "speed-partial" else "load_tensors: offloaded 25/25 layers to GPU")
        return {"fits": True, "total_mib": 1}
    monkeypatch.setattr(llama, "measure_vram", vram)
    monkeypatch.setattr(llama, "bench", lambda path: {"ngl": 24 if failure == "bench-under" else 99,
                                                        "pp512": 1, "tg128": 2})
    directory = tmp_path / "fresh"
    archive = tmp_path / "private.zip"
    if failure:
        with pytest.raises(ValueError):
            full.execute(directory, tmp_path / "prior")
        summary = json.loads((directory / "full-summary.json").read_text())
        assert summary["status"] == "failed"
        if failure in ("partial", "missing", "wrong-total", "changed-matrix"):
            assert not calls
        with pytest.raises(ValueError):
            full.private_archive(directory, archive)
        assert not archive.exists()
        return
    summary = full.execute(directory, tmp_path / "prior")
    assert calls == [(label if label != "reference-repeat" else "reference", label) for label in full.ROLES]
    assert summary["status"] == "complete"
    assert summary["condition_outcomes"] == 2580
    assert summary["repeat_outcomes"] == 516 and summary["total_task_requests"] == 3096
    assert summary["roles"]["reference"]["file_sha256"] == summary["roles"]["reference-repeat"]["file_sha256"]
    assert summary["roles"]["reference"]["suites"]["tools"]["sha256"] == summary["roles"]["reference-repeat"]["suites"]["tools"]["sha256"]
    assert "private-response" not in (directory / "full-summary.json").read_text()
    full.private_archive(directory, archive)
    with zipfile.ZipFile(archive) as z:
        assert len(z.namelist()) == 1 + len(full.GENERATION_FILES) + 36
        assert not any(".gguf" in n or "/logs/" in n for n in z.namelist())
        assert b"private-response" in z.read("quality/reference-repeat/items/reference/tools.jsonl")
    # Not publishable and never overwrite an existing archive.
    with pytest.raises(ValueError):
        full.private_archive(directory, archive)
    p = full.outcome_path(directory, "reference", "tools")
    p.write_text("tamper")
    with pytest.raises(ValueError, match="outcome data changed"):
        full.private_archive(directory, tmp_path / "other.zip")
