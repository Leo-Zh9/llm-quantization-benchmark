import json
from pathlib import Path

import pytest
from qrc import config, controlled_smoke as smoke, controlled_recipe as recipe, run
from qrc.suites import load


def materialized(root):
    root.mkdir()
    rows = {}
    for role, name in smoke.FILES.items():
        path = root / name
        path.write_bytes(role.encode())
        rows[role] = {"sha256": recipe.sha(path), "header": {"file_bytes": path.stat().st_size}}
    manifest = {"outputs": rows, "gpu": {"uuid": "GPU-test"}}
    (root / "manifest.json").write_text(json.dumps(manifest))
    return manifest


def local(tmp_path):
    files = tmp_path / "files"
    return smoke.LocalModel(config.load_model(recipe.MODEL), files, tmp_path / "smoke", materialized(files))


@pytest.mark.parametrize("mistake", ["missing", "tampered", "symlink", "manifest", "hardlink", "badrole"])
def test_fail_closed_local_download(tmp_path, monkeypatch, mistake):
    m = local(tmp_path)
    def forbidden(*args, **kwargs):
        pytest.fail("local file must never fall back to Hub")
    monkeypatch.setattr(run, "hf_hub_download", forbidden)
    run.download(m, "k-cal")
    file = m.dir / smoke.FILES["k-cal"]
    if mistake == "missing":
        file.unlink()
    elif mistake == "tampered":
        file.write_bytes(b"z" * file.stat().st_size)
    elif mistake in ("symlink", "hardlink"):
        other = tmp_path / "other"
        other.write_bytes(file.read_bytes())
        file.unlink()
        if mistake == "symlink":
            file.symlink_to(other)
        else:
            file.hardlink_to(other)
    elif mistake == "manifest":
        (m.dir / "manifest.json").write_text("{}")
    role = "anything" if mistake == "badrole" else "k-cal"
    with pytest.raises(ValueError):
        run.download(m, role)
    assert m.slug != config.load_model(recipe.MODEL).slug
    assert m.quality_dir() == tmp_path / "smoke" / "quality"


def test_public_download_unchanged(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    m = config.load_model(recipe.MODEL)
    calls = []
    def fake(repo, name, *, revision, local_dir):
        calls.append((repo, name, revision, local_dir))
        local_dir.mkdir(parents=True, exist_ok=True)
        (local_dir / name).write_bytes(b"gguf")
    monkeypatch.setattr(run, "hf_hub_download", fake)
    run.download(m, "Q4_K_M")
    run.download(m, "Q4_K_M")
    assert calls == [(m.repo, m.quants["Q4_K_M"], m.revision, m.dir)]


def test_no_full_grade(tmp_path):
    m = local(tmp_path)
    with pytest.raises(ValueError, match="compatibility smoke only"):
        run.quality(m)
    with pytest.raises(ValueError, match="compatibility smoke only"):
        run.speed(m)


@pytest.mark.parametrize("failure", [None, "bad-id", "error", "no-call", "partial-offload", "missing-offload", "ambiguous-offload", "fake-offload", "load-error"])
def test_smoke_orchestrates_fresh_generation(tmp_path, monkeypatch, failure):
    calls = []
    base = config.load_model(recipe.MODEL)
    monkeypatch.setattr(recipe, "execute", lambda root, budget: materialized(root))
    monkeypatch.setattr(smoke, "validate_generation", lambda root: (base, json.loads((root / "manifest.json").read_text())))
    monkeypatch.setattr(run, "input_fingerprints", lambda: {"test": "pinned"})
    def fake_run(m, role, out, suites, *, full_offload, on_ready):
        assert full_offload is True
        assert m.path(role).is_file()
        calls.append((role, tuple(suites)))
        (out / "logs").mkdir(exist_ok=True)
        if failure == "load-error":
            raise RuntimeError("private failure detail")
        log = {"partial-offload": "load_tensors: offloaded 23/24 layers to GPU",
               "missing-offload": "private response content",
               "ambiguous-offload": "load_tensors: offloaded 24/24 layers to GPU\nload_tensors: offloaded 23/24 layers to GPU",
               "fake-offload": "response: offloaded 24/24 layers to GPU",
               }.get(failure, "load_tensors: offloaded 24/24 layers to GPU")
        log_path = out / "logs" / (role + "-server.log")
        log_path.write_text(log)
        on_ready(log_path)
        root = out / "items" / role
        root.mkdir(parents=True)
        for suite in suites:
            ids = [str(it.get("id") or it.get("task_id") or it.get("key")) for it in load(suite)]
            rows = [{"id": i, "ok": failure != "no-call", "content": "mock",
                     "tool_calls": [] if failure == "no-call" else [{"name": "example"}]} for i in ids]
            if failure == "bad-id":
                rows[0]["id"] = "wrong"
            if failure == "error":
                rows[0]["error"] = "mock failure"
            (root / (suite + ".jsonl")).write_text("\n".join(json.dumps(r) for r in rows))
    monkeypatch.setattr(run, "run_tasks", fake_run)
    directory = tmp_path / "new"
    if failure:
        with pytest.raises(RuntimeError if failure == "load-error" else ValueError):
            smoke.smoke(directory)
        raw = (directory / "smoke-summary.json").read_text()
        summary = json.loads(raw)
        assert summary["status"] == "failed"
        assert summary["grading_allowed"] is False
        assert "private" not in raw
        expected = {"partial-offload": ("partial", 23, 24),
                    "missing-offload": ("missing", None, None),
                    "fake-offload": ("missing", None, None),
                    "load-error": ("missing", None, None),
                    "ambiguous-offload": ("ambiguous", None, None),
                    }.get(failure, ("full", 24, 24))
        assert summary["roles"]["reference"]["offload"] == dict(zip(("status", "offloaded", "total"), expected))
        if expected[0] != "full":
            assert not (directory / "smoke" / "items").exists()
    else:
        smoke.smoke(directory)
        summary = json.loads((directory / "smoke-summary.json").read_text())
        assert summary["grading_allowed"] is False
        assert summary["status"] == "compatibility_verified"
        assert summary["task_settings"]["full_offload"] is True
        assert summary["task_settings"]["log_verbosity"] == 4
        assert all(v["offload"] == {"status": "full", "offloaded": 24, "total": 24}
                   for v in summary["roles"].values())
        assert set(summary["roles"]) == set(smoke.FILES)
        assert sum(v["tools"]["n"] for v in summary["roles"].values()) == 400
        assert summary["roles"]["reference"]["longctx"]["n"] == 36
        assert calls == [(r, ("tools", "longctx") if r == "reference" else ("tools",))
                         for r in smoke.FILES]
    with pytest.raises(FileExistsError):
        smoke.smoke(directory)


def generation(tmp_path, monkeypatch):
    """Synthetic bytes/descriptors, real hash/shape/coverage verification."""
    from copy import deepcopy
    root = tmp_path / "gen"
    root.mkdir()
    base = config.load_model(recipe.MODEL)
    headers = {}
    def material(path, kind, byte, calibrated=False):
        sizes = {"BF16": 1024, "F16": 1024, "Q4_K": 288, "IQ4_XS": 272}
        path.write_bytes(b"x"*32 + byte*sizes[kind])
        metadata = {"quantize.imatrix.file": "calibration.gguf", "quantize.imatrix.dataset": "wiki.train.raw",
                    "quantize.imatrix.chunks_count": 128, "quantize.imatrix.entries_count": 1} if calibrated else {}
        header = {"metadata": metadata, "bits_per_parameter": sizes[kind] * 8 / 512,
                  "header_bytes": 32, "file_bytes": path.stat().st_size,
                  "tensors": [{"name": "blk.0.attn_q.weight", "dims": [256, 2], "type": kind,
                               "offset": 0, "params": 512}]}
        headers[path] = header
        return header
    (root / "source").mkdir()
    source = root / "source" / base.quants[base.reference]
    material(source, "BF16", b"a")
    monkeypatch.setattr(smoke, "SOURCE_SHA", recipe.sha(source))
    monkeypatch.setattr(smoke, "SOURCE_BYTES", source.stat().st_size)
    train = root / "wiki.train.raw"
    train.write_bytes(b"train")
    monkeypatch.setattr(recipe, "TRAIN_SHA", recipe.sha(train))
    monkeypatch.setattr(recipe, "TRAIN_BYTES", train.stat().st_size)
    matrix = root / "calibration.gguf"
    matrix.write_bytes(b"matrix")
    headers[matrix] = {"metadata": {"general.type": "imatrix", "imatrix.chunk_count": 128,
                                     "imatrix.chunk_size": 512, "imatrix.datasets": [str(train)]},
                       "tensors": [{"name": "matrix"}]}
    log = root / "imatrix.log"
    log.write_text("compute_imatrix: computing over 128 chunks, n_ctx=512, batch_size=512, n_seq=1\n"
                   f"save_imatrix: stored collected data after 128 chunks in {matrix}\n")
    cal, complete = recipe.verify_matrix(headers[matrix], log.read_text(), matrix)
    assert complete
    cal.update(text_sha256=recipe.sha(train), matrix_sha256=recipe.sha(matrix),
               source=smoke.data.SOURCES["wikitext"], member=recipe.TRAIN_MEMBER)
    monkeypatch.setattr(recipe, "local_header", lambda path: deepcopy(headers[path]))
    monkeypatch.setattr(config, "llama_build", lambda: recipe.BUILD)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-test")
    gpu = {"physical_index": 0, "uuid": "GPU-test", "cuda_visible_devices": "GPU-test",
           "pci_bus_id": "pci", "name": "Tesla T4", "vram_mib": 15360, "driver": "1"}
    monkeypatch.setattr(smoke.subprocess, "check_output", lambda *a, **kw: "GPU-test,pci,Tesla T4,15360,1\n")
    monkeypatch.setattr(config, "exe", lambda name: str(root / name))
    tools = {}
    for name in ("llama-server", "llama-imatrix", "llama-quantize"):
        path = root / name
        path.write_bytes(b"binary")
        lognames = [role + ".log" for role in smoke.FILES] if name == "llama-quantize" else [name + "-version.log"]
        for logname in lognames:
            (root / logname).write_text("build 13350, commit 557d16642")
        tools[name] = {"sha256": recipe.sha(path), "path": str(path), "build": recipe.BUILD,
                       "build_evidence": lognames}
    outputs = {}
    layouts = {}
    layout_rows = {}
    for role, name in smoke.FILES.items():
        path = root / name
        key = role.split("-")[0]
        kind = "F16" if role == "reference" else ("Q4_K" if key == "k" else "IQ4_XS")
        header = material(path, kind, b"b" if role.endswith("-cal") else b"a", role.endswith("-cal"))
        hashes = recipe.payload_hashes(path, header)
        outputs[role] = {"path": name, "sha256": recipe.sha(path),
                         "packed_sha256": recipe.packed_sha(hashes), "tensor_sha256": hashes,
                         "header": header}
        if role.endswith("-none"):
            observed = root / (key + "-observed.json")
            observed.write_text(json.dumps(header))
            assignment = root / (key + "-layout.txt")
            assignment.write_text(recipe.assignment(header))
            layouts[key] = {"observed_variant": recipe.RECIPES[key], "assignment_sha256": recipe.sha(assignment),
                            "observed_sha256": recipe.sha(observed)}
            layout_rows[key] = header
    pairs = {k: recipe.compare_payloads(h, outputs[k + "-none"]["tensor_sha256"],
                                       outputs[k + "-cal"]["tensor_sha256"]) for k, h in layout_rows.items()}
    manifest = {"cohort": smoke.COHORT, "status": "headers_verified", "grading_allowed": False,
                "expected_build": recipe.BUILD, "threads": recipe.THREADS, "gpu": gpu,
                "source": {"repo": base.repo, "revision": recipe.REVISION, "filename": source.name,
                           "sha256": recipe.sha(source), "bytes": source.stat().st_size},
                "tools": tools, "calibration": cal, "outputs": outputs, "layouts": layouts,
                "pair_comparisons": pairs, "coverage": {"k-cal": [], "iq-cal": []}}
    return root, manifest


@pytest.mark.parametrize("mistake", [None, "source", "build", "matrix", "coverage", "role", "layout", "pair", "bytes"])
def test_generation_revalidation(tmp_path, monkeypatch, mistake):
    root, m = generation(tmp_path, monkeypatch)
    if mistake == "source":
        m["source"]["sha256"] = "other"
    elif mistake == "build":
        m["tools"]["llama-server"]["sha256"] = "other"
    elif mistake == "matrix":
        m["calibration"]["save_events"] = []
    elif mistake == "coverage":
        (root / "k-cal.log").write_text("build 13350, commit 557d16642\nentry has partial data")
    elif mistake == "role":
        m["outputs"]["extra"] = {}
    elif mistake == "layout":
        (root / "k-layout.txt").write_text("different")
    elif mistake == "pair":
        m["pair_comparisons"]["k"] = {}
    elif mistake == "bytes":
        path = root / smoke.FILES["k-cal"]
        path.write_bytes(b"z"*path.stat().st_size)
    (root / "manifest.json").write_text(json.dumps(m))
    if mistake:
        with pytest.raises(ValueError):
            smoke.validate_generation(root)
    else:
        base, loaded = smoke.validate_generation(root)
        assert loaded == m
        assert base.slug == recipe.MODEL

@pytest.mark.parametrize("full_offload", [False, True])
def test_task_server_command_preserves_public_default(tmp_path, monkeypatch, full_offload):
    from types import SimpleNamespace
    from qrc import llama

    m = SimpleNamespace(path=lambda q: tmp_path / q, server_args=["--reasoning", "off"])
    commands = []
    def start(args, **kwargs):
        commands.append(args)
        return SimpleNamespace(poll=lambda: None, terminate=lambda: None, wait=lambda _: None)
    monkeypatch.setattr(llama, "CPU", False)
    monkeypatch.setattr(llama.subprocess, "Popen", start)
    monkeypatch.setattr(llama.requests, "get", lambda *a, **kw: SimpleNamespace(status_code=200))
    if full_offload:
        run.run_tasks(m, "reference", tmp_path, [], full_offload=True)
    else:
        run.run_tasks(m, "reference", tmp_path, [])
    args, = commands
    assert args[args.index("-c") + 1] == str(run.TASK_CTX)
    assert args[args.index("-np") + 1] == str(run.TASK_SLOTS)
    assert "-kvu" in args
    assert args[args.index("--reasoning") + 1] == "off"
    if full_offload:
        assert args[args.index("-ngl") + 1] == "99"
        assert args[args.index("-fit") + 1] == "off"
        assert args[args.index("-lv") + 1] == "4"
        assert "-fitc" not in args
    else:
        assert args[args.index("-fit") + 1] == "on"
        assert args[args.index("-fitc") + 1] == str(run.TASK_CTX)
        assert "-ngl" not in args and "-lv" not in args


@pytest.mark.parametrize("marker", ["load_tensors: offloaded 0/0 layers to GPU", "load_tensors: offloaded 25/24 layers to GPU"])
def test_invalid_offload_counts(marker):
    assert smoke.offload_evidence(marker)["status"] == "invalid"


@pytest.mark.parametrize("marker, expected", [
    ("load_tensors: offloaded 24/24 layers to GPU", "full"),
    ("I load_tensors: offloaded 24/24 layers to GPU", "full"),
    ("0.03.123.456 I load_tensors: offloaded 24/24 layers to GPU", "full"),
    ("response: offloaded 24/24 layers to GPU", "missing"),
    ("response: load_tensors: offloaded 24/24 layers to GPU", "missing"),
    ("load_tensors: offloaded 24/24 layers to GPU extra content", "missing"),
])
def test_startup_marker_format(marker, expected):
    assert smoke.offload_evidence(marker)["status"] == expected


@pytest.mark.parametrize("valid", [True, False])
def test_attestation_callback_precedes_real_task_dispatch(tmp_path, monkeypatch, valid):
    from contextlib import contextmanager
    from types import SimpleNamespace
    @contextmanager
    def server(path, log, **kwargs):
        log.parent.mkdir()
        log.write_text(("load_tensors: " if valid else "response: ") +
                       "offloaded 24/24 layers to GPU\n")
        yield
    monkeypatch.setattr(run.llama, "server", server)
    seen = []
    def assert_ready(log):
        evidence = smoke.offload_evidence(log.read_text())
        seen.append(evidence["status"])
        smoke.require(evidence["status"] == "full", "unverified")
    def load(name):
        assert seen == ["full"]
        return [{"id": "1"}]
    monkeypatch.setattr(run, "load", load)
    monkeypatch.setattr(run, "SUITES", {"tools": (lambda x: {"messages": [], "max_tokens": 1},
                                                 lambda x, y: True)})
    monkeypatch.setattr(run, "chat", lambda *a: {"content": "load_tensors: offloaded 24/24 layers to GPU"})
    m = SimpleNamespace(path=lambda q: tmp_path / q, server_args=[], chat_template_kwargs={})
    if valid:
        run.run_tasks(m, "reference", tmp_path, ["tools"], full_offload=True, on_ready=assert_ready)
        assert seen == ["full"]
        assert (tmp_path / "items/reference/tools.jsonl").exists()
    else:
        with pytest.raises(ValueError, match="unverified"):
            run.run_tasks(m, "reference", tmp_path, ["tools"], full_offload=True, on_ready=assert_ready)
        assert seen == ["missing"]
        assert not (tmp_path / "items").exists()
