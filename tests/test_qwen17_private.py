import json
from pathlib import Path
from types import SimpleNamespace
import zipfile

import pytest
from qrc import qwen17_private as p, run, llama, controlled_coding as coding, controlled_recipe as recipe


def test_model_config_and_metrics():
    model = p.config.load_model(p.MODEL)
    p.require_model(model)
    assert p.QUANTS == ("BF16", "Q8_0", "Q5_K_M", "Q4_K_M")
    assert p.full_marker("load_tensors: offloaded 29/29 layers to GPU")["status"] == "full"
    for marker in ["response: load_tensors: offloaded 29/29 layers to GPU",
                   "load_tensors: offloaded 28/29 layers to GPU",
                   "load_tensors: offloaded 28/28 layers to GPU"]:
        with pytest.raises(ValueError):
            p.full_marker(marker)
    p.kld_metrics({"ppl": 12.0}, True)
    with pytest.raises(ValueError):
        p.kld_metrics({"ppl": float("nan")}, True)
    with pytest.raises(ValueError):
        p.bench_metrics({"ngl": 24, "pp512": 1, "pp512_sd": 0, "tg128": 2, "tg128_sd": 0})


@pytest.mark.parametrize("failure", [None, "partial", "bad-id", "isolation", "bad-kl", "bad-vram", "bad-bench"])
def test_private_ladder_round_trip(tmp_path, monkeypatch, failure):
    proto = {"input_sha256": {"test": "pinned"}, "scoring_sha256": {},
             "task_settings": {}, "kl_chunks": 40}
    model = p.config.load_model(p.MODEL)
    monkeypatch.setattr(p.config, "load_model", lambda _name: model)
    monkeypatch.setattr(p, "protocol", lambda _m: proto)
    monkeypatch.setattr(p, "read_preflight", lambda path: None)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(p.config, "gpu", lambda: {"name": "Tesla T4"})
    monkeypatch.setattr(llama, "CPU", False)
    monkeypatch.setattr(llama, "require_gpu", lambda: None)
    monkeypatch.setattr(recipe, "selected_gpu", lambda: {"name": "Tesla T4", "vram_mib": 15360,
        "physical_index": 0, "uuid": "GPU-test", "cuda_visible_devices": "GPU-test"})
    monkeypatch.setattr(p, "binary_evidence", lambda: {"test": "verified"})
    monkeypatch.setattr(p, "verify_environment", lambda g, b: None)
    monkeypatch.setattr(p.data, "get", lambda _url: b"trusted canonical")
    def preflight(*args):
        if failure == "isolation":
            raise coding.IsolationError("kernel unavailable")
        return {"probes": "passed", "canonical_fixtures": 80}
    monkeypatch.setattr(coding, "preflight", preflight)
    monkeypatch.setattr(p, "download_verified", lambda m, q, header: ({}, {
        "source_bytes": p.PINS[q][0], "source_sha256": p.PINS[q][1],
        "local_bytes": p.PINS[q][0], "local_sha256": p.PINS[q][1]}))
    monkeypatch.setattr(p, "check_file", lambda *a: None)
    calls = []
    def kld(_path, logits, log, chunks, make_base):
        assert chunks == 40
        if make_base:
            logits.write_bytes(b"logits")
        if failure == "bad-kl":
            return {"ppl": None}
        return {"ppl": 12.0} if make_base else {"ppl": 13.0, "ppl_ratio": 1.1,
            "kld_mean": .1, "kld_p99": .2, "kld_max": .3, "same_top_p": 90}
    monkeypatch.setattr(llama, "kld", kld)
    def tasks(m, q, out, suites, *, on_ready, on_suite):
        log = out / "logs" / f"{q}-server.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("load_tensors: offloaded 28/29 layers to GPU" if failure == "partial"
                       else "load_tensors: offloaded 29/29 layers to GPU")
        on_ready(log)
        assert m.server_args == ["--reasoning", "off", "-lv", "4"]
        calls.append(q)
        for s in suites:
            path = out / "items" / q / f"{s}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            rows = [{"id": str(it.get("id") or it.get("task_id") or it.get("key")), "ok": True,
                     "content": "private", "tool_calls": [{"name": "private", "arguments": {}}]}
                    for it in run.load(s)]
            if failure == "bad-id":
                rows[0]["id"] = "bad"
            path.write_text("\n".join(json.dumps(r) for r in rows))
            on_suite(s, {})
    monkeypatch.setattr(run, "run_tasks", tasks)
    def vram(_path, out, ctx, extra):
        out.mkdir(parents=True, exist_ok=True)
        (out / f"vram-{ctx}.log").write_text("load_tensors: offloaded 28/29 layers to GPU"
            if failure == "bad-vram" else "load_tensors: offloaded 29/29 layers to GPU")
        return {"fits": True, "total_mib": 100}
    monkeypatch.setattr(llama, "measure_vram", vram)
    monkeypatch.setattr(llama, "bench", lambda path: {"ngl": 24 if failure == "bad-bench" else 99,
        "pp512": 10, "pp512_sd": 1, "tg128": 5, "tg128_sd": 1})
    out = tmp_path / "cohort"
    target = tmp_path / "private.zip"
    original = run.SUITES["coding"]
    if failure:
        with pytest.raises((ValueError, coding.IsolationError)):
            p.execute(out, tmp_path / "prior")
        assert json.loads((out / "summary.json").read_text())["status"] == "failed"
        assert run.SUITES["coding"] == original
        with pytest.raises(ValueError):
            p.private_archive(out, target)
        assert not target.exists()
        if failure in {"partial", "isolation", "bad-kl"}:
            assert not calls
        return
    result = p.execute(out, tmp_path / "prior")
    assert result["status"] == "complete"
    assert calls == list(p.QUANTS)
    assert run.SUITES["coding"] == original
    assert result["total_requests"] == 2064
    assert "private" not in (out / "summary.json").read_text().replace("private_only", "").replace("private ladder", "")
    p.private_archive(out, target)
    assert p.verify_archive(target)["cohort"] == p.COHORT
    with zipfile.ZipFile(target) as z:
        assert len(z.namelist()) == 25
        assert not any("logs" in n or n.endswith(".bin") for n in z.namelist())
    with pytest.raises(ValueError):
        p.private_archive(out, target)
    p.outcome_path(out, "BF16", "tools").write_text("tamper")
    with pytest.raises(ValueError):
        p.private_archive(out, tmp_path / "bad.zip")
