import json
import shutil

import pytest

from qrc import scores


@pytest.fixture
def cohort(tmp_path):
    root = tmp_path / "scores"
    shutil.copytree(scores.ROOT / "scores", root)
    return root


def mutate(root, change):
    file = root / "manifest.json"
    manifest = json.loads(file.read_text())
    change(manifest)
    file.write_text(json.dumps(manifest, indent=2) + "\n")


def test_published_scores():
    assert scores.validate(scores.ROOT / "scores") == 14448


@pytest.mark.parametrize("bad", ["0,0,anything", "0,0,2", "1,0,1", "0,0,1,anything"])
def test_noncanonical_outcomes_denied(cohort, bad):
    path = cohort / "0_0.csv"
    lines = path.read_text().splitlines()
    lines[1] = bad
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError):
        scores.validate(cohort)


def test_aggregate_mismatch(cohort):
    mutate(cohort, lambda m: m["summary"][0]["passed"].__setitem__(0, 999))
    with pytest.raises(ValueError, match="aggregate"):
        scores.validate(cohort)


@pytest.mark.parametrize("change", [
    lambda m: m.__setitem__("extra", "arbitrary"),
    lambda m: m.__setitem__("schema_version", True),
    lambda m: m["models"][0].__setitem__("revision", "wrong"),
    lambda m: m["models"][0].__setitem__("archive_sha256", "0"*64),
    lambda m: m["input_sha256"].__setitem__("tools", "wrong"),
    lambda m: m["summary"][0].__setitem__("content", "arbitrary"),
    lambda m: m["summary"][0]["metrics"].__setitem__("ppl", float("nan")),
    lambda m: m["summary"][0]["metrics"].__setitem__("ppl", "arbitrary"),
])
def test_no_arbitrary_public_fields(cohort, change):
    mutate(cohort, change)
    with pytest.raises(ValueError):
        scores.validate(cohort)


def test_extra_file_denied(cohort):
    (cohort / "unexpected.json").touch()
    with pytest.raises(ValueError, match="unexpected"):
        scores.validate(cohort)


def test_private_projection_only_accepts_known_unique_ids(tmp_path):
    path = tmp_path / "private.jsonl"
    path.write_text(json.dumps({"id": "fixture", "ok": True, "content": "not an output field"}) + "\n")
    assert scores.read_outcomes(path, ["fixture"]) == [True]
    path.write_text(path.read_text()*2)
    with pytest.raises(ValueError, match="duplicate"):
        scores.read_outcomes(path, ["fixture"])

def test_duplicate_json_field_denied(cohort):
    p = cohort / "manifest.json"
    p.write_text(p.read_text().replace('  "schema_version": 1,',
                                       '  "schema_version": "arbitrary",\n  "schema_version": 1,'))
    with pytest.raises(ValueError, match="noncanonical"):
        scores.validate(cohort)


def test_previous_cohort_prefix_is_not_a_complete_current_release(cohort):
    manifest = json.loads((cohort / "manifest.json").read_text())
    manifest["models"] = manifest["models"][:-1]
    manifest["summary"] = [row for row in manifest["summary"] if row["model_id"] != 4]
    (cohort / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for variant in range(4):
        (cohort / f"4_{variant}.csv").unlink()
    assert scores.validate(cohort, scores.MODELS[:-1]) == 12384
    with pytest.raises(ValueError, match="provenance/schema"):
        scores.validate(cohort)
    with pytest.raises(ValueError, match="previous public cohort"):
        scores.export(cohort.parent / "new", [cohort], [cohort])
