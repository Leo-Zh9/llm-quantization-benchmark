"""The static results page agrees with the committed sources it is built from."""
import csv
import importlib.util
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("site_build", ROOT / "site" / "build.py")
build = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build)
DATA = build.build()
COHORTS = {c["id"]: c for c in DATA["cohorts"]}


def rows(path):
    with open(ROOT / path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def response_outcomes(slug, quant):
    folder = ROOT / "results" / slug / "quality" / "items" / quant
    return sum(1 for f in folder.glob("*.jsonl") for line in f.read_text(encoding="utf-8").split("\n") if line.strip())


def test_totals_match_sources():
    summary = rows("results/summary.csv")
    serial = [r for r in summary if r["protocol"].startswith("serial;")]
    score_files = sorted((ROOT / "scores").glob("*_*.csv"))
    slugs = build.model_slugs()

    configurations = len(serial) + len(score_files)
    checkpoints = len({r["model"] for r in serial}) + len({f.name.split("_")[0] for f in score_files})
    outcomes = sum(response_outcomes(slugs[r["model"]], r["quant"]) for r in serial)
    outcomes += sum(len(rows(f.relative_to(ROOT))) for f in score_files)

    assert DATA["totals"] == {"checkpoints": checkpoints, "configurations": configurations, "outcomes": outcomes}
    # The figures claimed in README.md.
    assert (checkpoints, configurations, outcomes) == (11, 68, 35_088)
    historical = COHORTS["historical"]
    assert (historical["checkpoints"], historical["configurations"], historical["outcomes"]) == (1, 12, 6_192)
    assert configurations + historical["configurations"] == len(summary) + len(score_files)


def test_response_values_match_summary_csv_and_items():
    source = {(r["model"], r["quant"]): r for r in rows("results/summary.csv")}
    seen = set()
    for name in ("serial", "historical"):
        for model in COHORTS[name]["models"]:
            for q in model["quants"]:
                r = source[model["name"], q["quant"]]
                seen.add((model["name"], q["quant"]))
                assert q["scores"] == [float(r[s]) for s in build.SUITES]
                assert (q["vram_8k"], q["tg128"]) == (float(r["vram_8k_mib"]), float(r["tg128"]))
                for passed, items, score in zip(q["passed"], q["items"], q["scores"]):
                    assert abs(100 * passed / items - score) < 0.01
    assert seen == set(source)


def test_score_only_values_match_manifest():
    manifest = json.loads((ROOT / "scores" / "manifest.json").read_text(encoding="utf-8"))
    expected = {(r["model_id"], r["variant_id"]): r["passed"] for r in manifest["summary"]}
    for mid, model in enumerate(COHORTS["scores"]["models"]):
        assert model["slug"] == manifest["models"][mid]["slug"]
        for vid, q in enumerate(model["quants"]):
            assert q["passed"] == expected[mid, vid]
            assert q["items"] == manifest["suite_counts"]


def test_retention_picks_match_readme_table():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    table = readme.split("<!-- report:start -->")[1].split("<!-- report:end -->")[0]
    models = {m["slug"]: m for name in ("serial", "historical") for m in COHORTS[name]["models"]}
    checked = 0
    for line in table.splitlines():
        match = re.match(r"\| \[[^\]]+\]\(reports/([^)]+)\.md\)", line)
        if not match:
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        model = models[match.group(1)]
        assert cells[3:8] == [model["picks"][str(b)] or "—" for b in build.RETENTION_BUDGETS]
        assert cells[8] == (model["drop"]["quant"] if model["drop"] else "none tested")
        checked += 1
    assert checked == len(models)


def test_workload_picks_match_report_table():
    report = (ROOT / "reports" / "workload-priority-choice.md").read_text(encoding="utf-8")
    table = report.split("<!-- BEGIN GENERATED TABLES -->")[1]
    models = {m["slug"]: m for m in COHORTS["scores"]["models"]}
    checked = 0
    for line in table.splitlines():
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) != 7 or cells[0] not in models:
            continue
        picks = models[cells[0]]["picks"][{"8k": "8192", "32k": "32768"}[cells[1]]][cells[2].split()[0]]
        for pick, cell in zip(picks, cells[4:]):
            if cell == "No fit":
                assert pick is None
            else:
                quant, accuracy = re.match(r"(\S+) \(([\d.]+);", cell).groups()
                assert pick["quant"] == quant
                assert abs(pick["accuracy"] - float(accuracy)) <= 0.005 + 1e-9
        checked += 1
    assert checked == 20


def test_committed_data_is_current():
    assert (ROOT / "site" / "data.js").read_text(encoding="utf-8") == build.render()


def test_page_makes_no_external_requests():
    html = (ROOT / "site" / "index.html").read_text(encoding="utf-8")
    for target in re.findall(r'(?:src|href)="([^"]*)"', html):
        assert target == "data:," or (ROOT / "site" / target).is_file()
    code = (ROOT / "site" / "app.js").read_text(encoding="utf-8") + (ROOT / "site" / "style.css").read_text(encoding="utf-8")
    assert not re.search(r"https?://|fetch\(|XMLHttpRequest|WebSocket|sendBeacon|@import|url\(|import\(", code)


def test_report_links_point_to_files_in_the_repository():
    paths = [p for _, p in DATA["reports"]] + [row[2] for row in DATA["exclusions"]]
    for cohort in DATA["cohorts"]:
        paths += [p for _, p in cohort["links"]] + [m["report"] for m in cohort["models"]]
    paths += re.findall(r'link\("[^"]+", "([^"]+)"\)', (ROOT / "site" / "app.js").read_text(encoding="utf-8"))
    for path in paths:
        assert (ROOT / path).is_file(), path
