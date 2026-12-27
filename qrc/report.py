import csv
import json
from pathlib import Path

from .config import REPORTS, RESULTS, ROOT, Model, all_models, slug
from .suites import LABELS
from .audit import validate

BUDGETS_GB = [6, 8, 12, 16, 24]
HEADROOM_MIB = 512  # desktop, browser and driver overhead on a card that also drives a display
NOISE = 1.0  # points of overall retention treated as a tie when picking the recommended quant
START, END = "<!-- report:start -->", "<!-- report:end -->"


def _load(d: Path) -> dict:
    return {json.loads(f.read_text())["quant"]: json.loads(f.read_text()) for f in sorted(d.glob("*.json"))}


def collect(m: Model) -> dict:
    quality = _load(m.quality_dir())
    speed_root = RESULTS / m.slug / "speed"
    speed = {d.name: _load(d) for d in sorted(speed_root.iterdir())} if speed_root.exists() else {}
    return {"quality": quality, "speed": speed}


def _items(m: Model, quant: str) -> dict:
    out = {}
    for f in (m.quality_dir() / "items" / quant).glob("*.jsonl"):
        for line in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            out[(f.stem, r["id"])] = r["ok"]
    return out


def table_rows(m: Model, data: dict) -> list[dict]:
    q = data["quality"]
    ref = q.get(m.reference)
    if not ref:
        return []
    ref_items = _items(m, m.reference)
    rows = []
    for quant in m.quants:
        r = q.get(quant)
        if not r or "tasks" not in r:
            continue
        row = {"quant": quant, "size_gb": r.get("size_gb"), "reference": quant == m.reference,
               "kld": (r.get("kld") or {}).get("kld_mean"), "top1": (r.get("kld") or {}).get("same_top_p"),
               "ppl": (r.get("kld") or {}).get("ppl"),
               "quality_gpu": slug(ref["tasks_env"]["gpu"])}
        ret = []
        for s in LABELS:
            if s in r["tasks"] and s in ref["tasks"]:
                row[s] = r["tasks"][s]["score"]
                base = ref["tasks"][s]["score"]
                row[f"{s}_ret"] = 100 * row[s] / base if base else None
                if base:
                    ret.append(row[f"{s}_ret"])
        row["overall"] = sum(ret) / len(ret) if len(ret) == len(LABELS) else None
        row["macro_accuracy_pct"] = sum(row[s] for s in LABELS) / len(LABELS) if all(s in row for s in LABELS) else None
        row["macro_delta_pp"] = (row["macro_accuracy_pct"] - sum(ref["tasks"][s]["score"] for s in LABELS) / len(LABELS)
                                 if row["macro_accuracy_pct"] is not None else None)
        rets = [s for s in LABELS if row.get(f"{s}_ret") is not None]
        row["worst"] = min(rets, key=lambda s: row[f"{s}_ret"]) if rets else None
        items = _items(m, quant)
        shared = [k for k in items if k in ref_items]
        row["lost"] = sum(ref_items[k] and not items[k] for k in shared) if shared else None
        row["gained"] = sum(not ref_items[k] and items[k] for k in shared) if shared else None
        row["flips"] = 100 * (row["lost"] + row["gained"]) / len(shared) if shared else None
        row["paired_by_suite"] = {}
        for suite in LABELS:
            keys = [k for k in shared if k[0] == suite]
            if keys:
                row["paired_by_suite"][suite] = (
                    sum(ref_items[k] and not items[k] for k in keys),
                    sum(not ref_items[k] and items[k] for k in keys),
                )
        for gpu_slug, sp in data["speed"].items():
            s = sp.get(quant, {})
            v = s.get("vram", {})
            row.setdefault("speed", {})[gpu_slug] = {
                "gpu": s.get("gpu", {}).get("name", gpu_slug),
                "tg": s.get("bench", {}).get("tg128"), "pp": s.get("bench", {}).get("pp512"),
                "ngl": s.get("bench", {}).get("ngl"),
                "vram8k": v.get("8192", {}).get("total_mib") if v.get("8192", {}).get("fits") else None,
                "vram32k": v.get("32768", {}).get("total_mib") if v.get("32768", {}).get("fits") else None,
            }
        rows.append(row)
    return rows


def _vram(row) -> float | None:
    return row.get("speed", {}).get(row.get("quality_gpu"), {}).get("vram8k")


def _tg(row):
    s = row.get("speed", {}).get(row.get("quality_gpu"), {})
    return s.get("tg"), s.get("gpu")


def pick(rows: list, budget_gb: int):
    fits = [r for r in rows if _vram(r) and _vram(r) + HEADROOM_MIB <= budget_gb * 1024 and r["overall"] is not None]
    if not fits:
        return None
    best = max(r["overall"] for r in fits)
    return min((r for r in fits if r["overall"] >= best - NOISE), key=lambda r: r["size_gb"])


def falloff(rows: list):
    """Largest quant that keeps under 95% overall, or under 85% on any one suite."""
    for r in sorted(rows, key=lambda r: -r["size_gb"]):
        if r["reference"]:
            continue
        if (r["overall"] is not None and r["overall"] < 95) or (r["worst"] and r[f"{r['worst']}_ret"] < 85):
            return r, r["worst"]
    return None, None


def verdict(rows: list) -> str:
    parts = []
    for b in (6, 8, 12):
        p = pick(rows, b)
        if p:
            parts.append(f"on {b} GB at 8k context use {p['quant']}")
    r, worst = falloff(rows)
    if r:
        parts.append(f"quality drops at {r['quant']} ({LABELS[worst].lower()} hit hardest)")
    if not parts:
        return "Pending."
    text = "; ".join(parts)
    return text[0].upper() + text[1:] + "."


def _f(v, fmt="{:.0f}", none="—"):
    return none if v is None else fmt.format(v)


def cohort(ref: dict) -> str:
    workers = ref["tasks"]["longctx"].get("workers")
    mode = "serial" if workers == 1 else "legacy / concurrent" if workers is None else f"{workers} workers"
    evidence = "input/scorer hashes recorded" if ref.get("input_sha256") and ref.get("scoring_sha256") else "input/scorer hashes unrecorded"
    return f"{mode}; {evidence}"


def model_page(m: Model, rows: list, data: dict) -> str:
    ref = data["quality"][m.reference]
    gpus = {g: s["gpu"] for r in rows for g, s in r.get("speed", {}).items()}
    env = ref.get("tasks_env", {})
    repo_url = f"https://huggingface.co/{m.repo}"
    if m.revision:
        repo_url += f"/tree/{m.revision}"
    lines = [f"# {m.name}", "",
             " · ".join(x for x in (f"Released {m.released}", m.params, m.license) if x)
             + f" · GGUFs from [{m.repo}]({repo_url})", "",
             f"**Verdict:** {verdict(rows)}", "", f"**Long-context protocol:** {cohort(ref)}.", ""]
    if m.notes:
        lines += [m.notes, ""]
    if (RESULTS / m.slug / "README.md").exists():
        lines += [f"[Run provenance and limitations](../results/{m.slug}/README.md)", ""]
    head = ["Quant", "GB", "VRAM 8k", "VRAM 32k"]
    for g in gpus.values():
        head += [f"tok/s {g}", f"prefill {g}"]
    head += ["KLD", "Top-1 same"] + [LABELS[s] for s in LABELS] + ["Overall retained", "Worst", "Flips", "Lost / gained", "Macro accuracy", "Delta pp"]
    lines += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        sp = r.get("speed", {})
        any_sp = sp.get(r.get("quality_gpu"), {})
        cells = [f"**{r['quant']}**" if r["reference"] else r["quant"], _f(r["size_gb"], "{:.2f}"),
                 _f(any_sp.get("vram8k") and any_sp["vram8k"] / 1024, "{:.1f} GB"),
                 _f(any_sp.get("vram32k") and any_sp["vram32k"] / 1024, "{:.1f} GB")]
        for g in gpus:
            s = sp.get(g, {})
            partial = s.get("ngl") not in (None, 99)
            cells += [_f(s.get("tg")) + ("*" if partial else ""), _f(s.get("pp"))]
        if r["reference"]:
            cells += ["0", "100%"] + [_f(r.get(s), "{:.0f}") for s in LABELS] + ["ref", "—", "—", "—"]
        else:
            cells += [_f(r["kld"], "{:.3f}"), _f(r["top1"], "{:.1f}%")]
            cells += [_f(r.get(f"{s}_ret"), "{:.0f}%") for s in LABELS]
            worst = f"{LABELS[r['worst']]} {r[r['worst'] + '_ret']:.0f}%" if r["worst"] else "—"
            cells += [_f(r["overall"], "{:.1f}%"), worst, _f(r["flips"], "{:.1f}%"),
                      f"{r['lost']} / {r['gained']}" if r["lost"] is not None else "—"]
        cells += [_f(r["macro_accuracy_pct"], "{:.2f}%"), _f(r["macro_delta_pp"], "{:+.2f}")]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "### Changed answers by suite (lost / gained)", "",
              "| Quant | " + " | ".join(LABELS.values()) + " |", "|" + "---|" * (1 + len(LABELS))]
    for r in rows:
        if r["reference"]:
            continue
        pairs = r["paired_by_suite"]
        cells = [r["quant"]] + [f"{pairs[s][0]} / {pairs[s][1]}" if s in pairs else "—" for s in LABELS]
        lines.append("| " + " | ".join(cells) + " |")
    n = {s: ref["tasks"][s]["n"] for s in LABELS if s in ref["tasks"]}
    lines += ["",
              f"The {m.reference} row shows raw scores (% correct). Every other row is the % of the {m.reference} "
              "score it keeps. Overall equally weights all six suites and is undefined if any reference score is zero; Worst is the measurable suite that lost the most. "
              f"Macro accuracy is the equal-weight mean of absolute suite accuracies; Delta pp is its percentage-point difference from {m.reference}. Flips is the share of items whose pass/fail differs from {m.reference}, which shows changes "
              "that averages hide. Lost / gained counts reference passes that became misses and reference misses that became passes; "
              "the table above breaks those counts down by suite. Both directions can change while net accuracy stays flat. With "
              f"{min(n.values())}–{max(n.values())} items per suite, small differences are descriptive, not a test of statistical significance.",
              "",
              f"Quality measured on {env.get('gpu', '?')} with llama.cpp {env.get('llama_cpp', '?')}; KLD over "
              f"{ref.get('kld_env', {}).get('chunks', '?')}×512 tokens of wikitext-2 against {m.reference}. "
              "VRAM is llama.cpp's reported CUDA buffer total (weights + KV + compute) on the quality-run GPU, not system RAM. Full layer offload does not guarantee every tensor is GPU-resident. "
              "\\* = didn't fit on that card, so some layers ran on the CPU.", ""]
    return "\n".join(lines)


def build():
    REPORTS.mkdir(exist_ok=True)
    summary, csv_rows = [], []
    audited = []
    for m in sorted(all_models(), key=lambda m: m.released, reverse=True):
        data = collect(m)
        if not data["quality"]:
            continue
        validate(m)
        audited.append((m, data))
    for m, data in audited:
        rows = table_rows(m, data)
        ref = data["quality"][m.reference]
        (REPORTS / f"{m.slug}.md").write_text(model_page(m, rows, data), encoding="utf-8")
        picks = [pick(rows, b) for b in BUDGETS_GB]
        r, worst = falloff(rows)
        summary.append(f"| [{m.name}](reports/{m.slug}.md) | {m.released} | {m.params} | "
                       + " | ".join(p["quant"] if p else "—" for p in picks)
                       + f" | {r['quant'] if r else 'none tested'} | {cohort(ref)} |")
        for row in rows:
            tg, g = _tg(row)
            csv_rows.append({"model": m.name, "released": m.released, "quant": row["quant"], "size_gb": row["size_gb"],
                             "vram_8k_mib": _vram(row), "tg128": tg, "speed_gpu": g, "kld": row["kld"],
                             "same_top1_pct": row["top1"], **{s: row.get(s) for s in LABELS},
                             "overall_retained_pct": None if row["reference"] else row["overall"],
                             "flips_pct": row["flips"], "macro_accuracy_pct": row["macro_accuracy_pct"],
                             "macro_delta_pp": row["macro_delta_pp"], "protocol": cohort(ref),
                             "model_revision": m.revision or "unrecorded",
                             "input_sha256": json.dumps(ref.get("input_sha256"), sort_keys=True),
                             "scoring_sha256": json.dumps(ref.get("scoring_sha256"), sort_keys=True),
                             "task_settings": json.dumps(ref.get("task_settings"), sort_keys=True),
                             "reference_passes_lost": row["lost"], "reference_misses_recovered": row["gained"]})
    head = ["| Model | Released | Params | " + " | ".join(f"{b} GB" for b in BUDGETS_GB) + " | Quality drops at | Protocol |",
            "|" + "---|" * (5 + len(BUDGETS_GB))]
    block = "\n".join([START, *(head + summary if summary else ["_First model in progress._"]), END])
    readme = ROOT / "README.md"
    text = readme.read_text(encoding="utf-8")
    pre, rest = text.split(START, 1)
    readme.write_text(pre + block + rest.split(END, 1)[1], encoding="utf-8")
    if csv_rows:
        with open(RESULTS / "summary.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
            w.writeheader()
            w.writerows(csv_rows)
    print(f"report: {len(summary)} models")
