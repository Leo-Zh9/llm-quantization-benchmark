import json
import shutil
import zipfile

import pytest

from qrc import audit
from qrc.config import RESULTS, load_model


@pytest.fixture
def qwen(tmp_path):
    m = load_model("qwen3.5-4b")
    root = tmp_path / "results"
    shutil.copytree(RESULTS / m.slug, root / m.slug)
    return m, root


def test_audit_complete(qwen):
    m, root = qwen
    audit.validate(m, root, full_offload=True)


def test_reject_missing_quant(qwen):
    m, root = qwen
    (root / m.slug / "quality" / "Q4_K_M.json").unlink()
    with pytest.raises(ValueError, match="missing"):
        audit.validate(m, root)


def test_reject_smoke(qwen):
    m, root = qwen
    p = root / m.slug / "quality" / "items" / m.reference / "tools.jsonl"
    p.write_text("\n".join(p.read_text().splitlines()[:5]))
    with pytest.raises(ValueError, match="item IDs"):
        audit.validate(m, root)


def test_reject_wrong_aggregate(qwen):
    m, root = qwen
    p = root / m.slug / "quality" / "Q4_K_M.json"
    r = json.loads(p.read_text())
    r["tasks"]["math"]["score"] = 0
    p.write_text(json.dumps(r))
    with pytest.raises(ValueError, match="score does not match"):
        audit.validate(m, root)


def test_ingest_rejects_partial_before_copy(qwen, tmp_path):
    m, root = qwen
    archive = tmp_path / "partial.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.write(root / m.slug / "quality" / "BF16.json", f"results/{m.slug}/quality/BF16.json")
    dest = tmp_path / "published"
    with pytest.raises(ValueError, match="missing"):
        audit.ingest(archive, dest)
    assert not dest.exists()


def test_ingest_complete(qwen, tmp_path):
    m, root = qwen
    archive = tmp_path / "full.zip"
    with zipfile.ZipFile(archive, "w") as z:
        for p in (root / m.slug).rglob("*"):
            if p.is_file():
                z.write(p, str(p.relative_to(root.parent)))
    dest = tmp_path / "published"
    audit.ingest(archive, dest)
    audit.validate(m, dest)


def test_ingest_rejects_traversal(tmp_path):
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("results/qwen3.5-4b/../../garbage", "bad")
    with pytest.raises(ValueError, match="unsafe archive"):
        audit.ingest(archive, tmp_path / "published")
    assert not (tmp_path / "garbage").exists()


def test_reject_api_error(qwen):
    m, root = qwen
    p = root / m.slug / "quality" / "items" / m.reference / "tools.jsonl"
    rows = [json.loads(line) for line in p.read_text().splitlines()]
    rows[0]["content"] = "ERROR: connection refused"
    p.write_text("\n".join(json.dumps(r) for r in rows))
    with pytest.raises(ValueError, match="request errors"):
        audit.validate(m, root)


def test_reject_wrong_chunks(qwen):
    m, root = qwen
    p = root / m.slug / "quality" / "BF16.json"
    r = json.loads(p.read_text())
    r["kld_env"]["chunks"] = 1
    p.write_text(json.dumps(r))
    with pytest.raises(ValueError, match="KL chunks"):
        audit.validate(m, root)


def test_revision_is_pinned():
    m = load_model("ministral-3-3b-instruct-2512")
    assert len(m.revision) == 40
    assert m.dir.name == m.revision
    assert "F16-from-BF16" in m.path(m.reference).name


def test_audit_rejects_mixed_input_fingerprints(qwen):
    m, root = qwen
    p = root / m.slug / "quality" / "Q4_K_M.json"
    r = json.loads(p.read_text())
    r["input_sha256"] = {"coding": "not-the-same"}
    p.write_text(json.dumps(r))
    with pytest.raises(ValueError, match="inconsistent input hashes"):
        audit.validate(m, root)


def test_audit_rejects_mixed_longctx_concurrency(qwen):
    m, root = qwen
    p = root / m.slug / "quality" / "Q4_K_M.json"
    r = json.loads(p.read_text())
    r["tasks"]["longctx"]["workers"] = 1
    p.write_text(json.dumps(r))
    with pytest.raises(ValueError, match="inconsistent long-context concurrency"):
        audit.validate(m, root)


def test_audit_rejects_mixed_scorer_fingerprints(qwen):
    m, root = qwen
    p = root / m.slug / "quality" / "Q4_K_M.json"
    r = json.loads(p.read_text())
    r["scoring_sha256"] = {"suites.py": "different-revision"}
    p.write_text(json.dumps(r))
    with pytest.raises(ValueError, match="inconsistent scoring_sha256"):
        audit.validate(m, root)


def test_phi_tool_template_is_pinned():
    import hashlib

    m = load_model("phi-4-mini-instruct")
    assert m.server_args[0] == "--chat-template"
    assert hashlib.sha256(m.server_args[1].encode()).hexdigest() == (
        "0867eaeee21ab85916f598ffb76832e77affecc76b69ed08d7dea06d6dc7f66c"
    )


def test_audit_rejects_unrecorded_template():
    m = load_model("llama-3.2-3b-instruct")
    m.server_args = load_model("phi-4-mini-instruct").server_args
    with pytest.raises(ValueError, match="recorded chat template"):
        audit.validate(m)
