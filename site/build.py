"""Generate site/data.js from committed results. Standard library only.

    python site/build.py

Cohorts are built separately and nothing is averaged across them. The two
recommendation rules are the repository's own: README.md / qrc/report.py for the
response cohorts and reports/workload-priority-choice.md for the score-only one.
"""
import csv
import json
import re
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "site" / "data.js"
REPO_URL = "https://github.com/Leo-Zh9/quantization-benchmark/blob/main/"
SUITES = ["coding", "math", "reasoning", "longctx", "tools", "instruct"]
LABELS = ["Coding", "Math", "Reasoning", "Long context", "Tools", "Instructions"]

HEADROOM_MIB = 512
RETENTION_BUDGETS = [6, 8, 12, 16, 24]
RETENTION_NOISE = 1.0
WORKLOAD_BUDGETS = [2, 4]
CONTEXTS = [8192, 32768]
WORKLOADS = [
    ("Balanced", [1, 1, 1, 1, 1, 1]),
    ("Code / numeric", [3, 3, 3, 1, 1, 1]),
    ("Tool / document", [1, 1, 1, 3, 3, 3]),
]

EXCLUSIONS = [
    ["Phi-4 Mini Instruct", "No structured tool calls on the smoke test; compatibility exclusion, not a zero score.",
     "models/phi-4-mini-tool-template.md"],
    ["Gemma 3 4B IT", "Pinned templates lack the native tool API; no GPU ladder run.",
     "models/gemma-tool-compatibility.md"],
    ["Llama 3.2 1B Instruct", "Reference run hit HTTP 500 errors in the tool suite; no complete ladder.",
     "models/llama-3.2-1b-instruct.yaml"],
    ["Falcon H1 1.5B and SmolLM3", "Not eligible for the prospective tail-excess test (native tool support).",
     "reports/tail-excess-protocol.md"],
    ["Five-suite (no coding) study", "No graded run yet; its scores will not be mixed with these.",
     "reports/noncoding-cohort-protocol.md"],
    ["Controlled recipe study", "Compatibility checks only; no graded results.",
     "reports/controlled-recipe-plan.md"],
]


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def model_slugs():
    out = {}
    for path in sorted((ROOT / "models").glob("*.yaml")):
        text = path.read_text(encoding="utf-8")
        name = re.search(r"^name:\s*(.+?)\s*$", text, re.M).group(1).strip("\"'")
        out[name] = re.search(r"^slug:\s*(\S+)", text, re.M).group(1)
    return out


def num(value):
    return float(value) if value not in ("", None) else None


def response_quant(slug, row):
    quant = row["quant"]
    outcomes = {}
    for suite in SUITES:
        path = ROOT / "results" / slug / "quality" / "items" / quant / f"{suite}.jsonl"
        lines = path.read_text(encoding="utf-8").split("\n")
        items = [json.loads(line) for line in lines if line.strip()]
        outcomes[suite] = (sum(bool(x["ok"]) for x in items), len(items))
    speed_file = next((ROOT / "results" / slug / "speed").glob(f"*/{quant}.json"))
    speed = json.loads(speed_file.read_text(encoding="utf-8"))
    long_vram = speed["vram"].get("32768", {})
    return {
        "quant": quant,
        "size_gb": num(row["size_gb"]),
        "vram_8k": num(row["vram_8k_mib"]),
        "vram_32k": long_vram.get("total_mib") if long_vram.get("fits") else None,
        "tg128": num(row["tg128"]),
        "pp512": speed.get("bench", {}).get("pp512"),
        "scores": [num(row[s]) for s in SUITES],
        "passed": [outcomes[s][0] for s in SUITES],
        "items": [outcomes[s][1] for s in SUITES],
        "macro": num(row["macro_accuracy_pct"]),
        "retention": num(row["overall_retained_pct"]),
    }


def retention_rules(quants):
    """README rule: smallest file within 1 point of the best retention that fits at 8k."""
    ref = quants[0]
    retention = {q["quant"]: 100.0 if q is ref else q["retention"] for q in quants}
    picks = {}
    for budget in RETENTION_BUDGETS:
        fits = [q for q in quants if q["vram_8k"] and q["vram_8k"] + HEADROOM_MIB <= budget * 1024
                and retention[q["quant"]] is not None]
        if not fits:
            picks[str(budget)] = None
            continue
        best = max(retention[q["quant"]] for q in fits)
        near = [q for q in fits if retention[q["quant"]] >= best - RETENTION_NOISE]
        picks[str(budget)] = min(near, key=lambda q: q["size_gb"])["quant"]
    drop = None
    for q in sorted(quants[1:], key=lambda q: -q["size_gb"]):
        kept = [(100 * score / base, i) for i, (score, base) in enumerate(zip(q["scores"], ref["scores"])) if base]
        worst, index = min(kept)
        overall = retention[q["quant"]]
        if (overall is not None and overall < 95) or worst < 85:
            drop = {"quant": q["quant"], "suite": LABELS[index]}
            break
    return picks, drop


def response_models(rows):
    slugs = model_slugs()
    models = []
    for name in dict.fromkeys(r["model"] for r in rows):
        slug = slugs[name]
        quants = [response_quant(slug, r) for r in rows if r["model"] == name]
        if quants[0]["quant"] != "BF16":
            raise ValueError(f"{slug}: reference row must come first")
        picks, drop = retention_rules(quants)
        models.append({"slug": slug, "name": name, "report": f"reports/{slug}.md",
                       "quants": quants, "picks": picks, "drop": drop})
    return models


def workload_pick(quants, weights, context, budget):
    """Fastest decode among fitting variants within 1 pp of the best weighted accuracy."""
    key = "vram_8k" if context == 8192 else "vram_32k"
    fits = [(i, q) for i, q in enumerate(quants) if q[key] + HEADROOM_MIB <= budget * 1024]
    if not fits:
        return None
    accuracy = {
        i: 100 * sum(w * Fraction(p, n) for w, p, n in zip(weights, q["passed"], q["items"])) / sum(weights)
        for i, q in fits
    }
    best = max(accuracy.values())
    i, q = min((x for x in fits if best - accuracy[x[0]] <= 1),
               key=lambda x: (-x[1]["tg128"], x[1][key], x[0]))
    return {"quant": q["quant"], "accuracy": round(float(accuracy[i]), 4)}


def score_models():
    scores = ROOT / "scores"
    manifest = json.loads((scores / "manifest.json").read_text(encoding="utf-8"))
    names = {slug: name for name, slug in model_slugs().items()}
    metrics = {(r["model_id"], r["variant_id"]): r["metrics"] for r in manifest["summary"]}
    order = [manifest["suite_names"].index(s) for s in SUITES]
    models = []
    for model in manifest["models"]:
        mid, slug = model["model_id"], model["slug"]
        quants = []
        for vid, quant in enumerate(model["variants"]):
            rows = read_csv(scores / f"{mid}_{vid}.csv")
            suites = [[int(r["ok"]) for r in rows if int(r["suite_id"]) == sid] for sid in order]
            m = metrics[mid, vid]
            rates = [sum(s) / len(s) for s in suites]
            quants.append({
                "quant": quant, "size_gb": m["size_gb"],
                "vram_8k": m["vram_8192_mib"], "vram_32k": m["vram_32768_mib"],
                "tg128": m["tg128"], "pp512": m["pp512"],
                "scores": [round(100 * r, 2) for r in rates],
                "passed": [sum(s) for s in suites],
                "items": [len(s) for s in suites],
                "macro": round(100 * sum(rates) / len(rates), 4),
                "retention": None,
            })
        reference = quants[model["reference_id"]]["macro"]
        for q in quants:
            q["retention"] = round(100 * q["macro"] / reference, 4)
        picks = {
            str(context): {
                str(budget): [workload_pick(quants, w, context, budget) for _, w in WORKLOADS]
                for budget in WORKLOAD_BUDGETS
            }
            for context in CONTEXTS
        }
        report = "reports/minicpm5-1b.md" if slug == "minicpm5-1b" else "scores/README.md"
        models.append({"slug": slug, "name": names[slug], "report": report, "quants": quants, "picks": picks})
    return models


def cohort(ident, title, label, note, rule, links, models):
    return {
        "id": ident, "title": title, "label": label, "note": note, "rule": rule, "links": links,
        "checkpoints": len(models),
        "configurations": sum(len(m["quants"]) for m in models),
        "outcomes": sum(sum(q["items"]) for m in models for q in m["quants"]),
        "models": models,
    }


def build():
    rows = read_csv(ROOT / "results" / "summary.csv")
    serial = [r for r in rows if r["protocol"].startswith("serial;")]
    historical = [r for r in rows if r["protocol"].startswith("legacy")]
    if len(serial) + len(historical) != len(rows):
        raise ValueError("results/summary.csv has a protocol that belongs to no cohort")
    cohorts = [
        cohort("serial", "Six-suite serial ladders with public responses", "Current protocol",
               "Serial long-context requests; input and scorer hashes recorded. Also the predictor development data.",
               "retention",
               [["Cross-model comparison", "reports/comparing-models.md"], ["results/summary.csv", "results/summary.csv"]],
               response_models(serial)),
        cohort("scores", "Score-only ladders", "Score-only",
               "Exact pass/fail and aggregate metrics only. Answers are not published, so verdicts cannot be regraded.",
               "workload",
               [["Dataset", "scores/README.md"], ["Workload priorities", "reports/workload-priority-choice.md"],
                ["Retention decomposition", "reports/score-retention-analysis.md"]],
               score_models()),
        cohort("historical", "Earlier concurrent Qwen ladder", "Historical",
               "Two concurrent requests; input and scorer hashes unrecorded. Excluded from the headline totals. "
               "Do not compare across cohorts.",
               "retention", [["Model report", "reports/qwen3.5-4b.md"]], response_models(historical)),
    ]
    comparable = [c for c in cohorts if c["id"] != "historical"]
    return {
        "repo_url": REPO_URL,
        "suites": LABELS,
        "workloads": [name for name, _ in WORKLOADS],
        "totals": {k: sum(c[k] for c in comparable) for k in ("checkpoints", "configurations", "outcomes")},
        "cohorts": cohorts,
        "reports": [
            ["What predicts capability loss", "reports/predictor-conclusion.md"],
            ["README and recommendation table", "README.md"],
            ["Tail-excess protocol (prospective test not run)", "reports/tail-excess-protocol.md"],
            ["Independent-family protocol", "reports/independent-family-test.md"],
            ["Scoring sensitivity", "reports/scoring-sensitivity.md"],
        ],
        "exclusions": EXCLUSIONS,
    }


def render():
    body = json.dumps(build(), separators=(",", ":"), sort_keys=True)
    return f"// Generated by site/build.py. Do not edit.\nwindow.SITE_DATA={body};\n"


if __name__ == "__main__":
    OUT.write_bytes(render().encode("utf-8"))
    print(f"wrote {OUT.relative_to(ROOT)}")
