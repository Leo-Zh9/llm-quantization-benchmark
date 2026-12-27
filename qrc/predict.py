"""Exploratory prediction on explicitly selected, previously audited serial ladders."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

QUANTS = ("Q8_0", "Q5_K_M", "Q4_K_M")
SUITES = ("coding", "math", "reasoning", "longctx", "tools", "instruct")


def read_json(path):
    return json.loads(path.read_text())


def outcomes(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    result = {r["id"]: r["ok"] for r in rows}
    if len(result) != len(rows) or any(type(v) is not bool for v in result.values()):
        raise ValueError(f"invalid outcomes: {path}")
    if any(r.get("error") or r.get("content", "").startswith("ERROR:") for r in rows):
        raise ValueError(f"request errors: {path}")
    return result


def log_ratio(value, anchor):
    if not (math.isfinite(value) and math.isfinite(anchor) and value > 0 and anchor > 0):
        raise ValueError("log ratio requires positive, finite divergence or disagreement")
    return math.log(value / anchor)


def observations(root, slug):
    root = root / slug / "quality"
    ref = read_json(root / "BF16.json")
    if not ref.get("revision") or not ref.get("input_sha256") or not ref.get("scoring_sha256"):
        raise ValueError(f"{slug}: unpinned protocol")
    if ref["task_settings"]["longctx_workers"] != 1:
        raise ValueError(f"{slug}: nonserial long context")
    anchor = read_json(root / "Q8_0.json")["kld"]
    reference = {s: outcomes(root / "items" / "BF16" / f"{s}.jsonl") for s in SUITES}
    rows = []
    for q in QUANTS:
        report = read_json(root / f"{q}.json")
        for key in ("revision", "input_sha256", "scoring_sha256", "task_settings", "tasks_env", "kld_env"):
            if report[key] != ref[key]:
                raise ValueError(f"{slug}/{q}: inconsistent {key}")
        kld = report["kld"]
        features = {
            "kl": log_ratio(kld["kld_mean"], anchor["kld_mean"]),
            "disagreement": log_ratio(100 - kld["same_top_p"], 100 - anchor["same_top_p"]),
        }
        losses, passed, deltas = 0, 0, []
        for s in SUITES:
            old = reference[s]
            new = outcomes(root / "items" / q / f"{s}.jsonl")
            if old.keys() != new.keys():
                raise ValueError(f"{slug}/{q}/{s}: mismatched IDs")
            lost = sum(old[i] and not new[i] for i in old)
            gained = sum(not old[i] and new[i] for i in old)
            n_pass = sum(old.values())
            losses += lost
            passed += n_pass
            deltas.append(100 * (gained - lost) / len(old))
            rows.append({"model": slug, "suite": s, "quant": q, "loss": 100 * lost / n_pass if n_pass else None, "delta": deltas[-1], **features})
        rows.append({"model": slug, "suite": "all", "quant": q, "loss": 100 * losses / passed if passed else None, "delta": mean(deltas), **features})
    fingerprint = (ref["input_sha256"], ref["scoring_sha256"], ref["tasks_env"])
    return rows, fingerprint


def estimate(train, test, outcome, feature=None):
    """Train per-format averages; optional single pooled residual slope."""
    means = {}
    centers = {}
    for q in QUANTS:
        group = [r for r in train if r["quant"] == q]
        means[q] = mean(r[outcome] for r in group)
        if feature:
            centers[q] = mean(r[feature] for r in group)
    slope = 0
    if feature:
        xs = [r[feature] - centers[r["quant"]] for r in train]
        ys = [r[outcome] - means[r["quant"]] for r in train]
        denom = sum(x*x for x in xs)
        slope = sum(x*y for x, y in zip(xs, ys)) / denom if denom else 0
    return [means[r["quant"]] + (slope * (r[feature] - centers[r["quant"]]) if feature else 0) for r in test]


def evaluate(rows, groups, suite="all"):
    rows = [r for r in rows if r["suite"] == suite]
    metrics = {}
    for outcome in ("loss", "delta"):
        for feature in (None, "kl", "disagreement"):
            errors = []
            valid = [r for r in rows if r[outcome] is not None]
            for group in sorted(set(groups.values())):
                train = [r for r in valid if groups[r["model"]] != group]
                test = [r for r in valid if groups[r["model"]] == group]
                if not train or not test or set(r["quant"] for r in train) != set(QUANTS):
                    continue
                predicted = estimate(train, test, outcome, feature)
                errors.extend(abs(p - r[outcome]) for p, r in zip(predicted, test))
            metrics[(outcome, feature or "format")] = (mean(errors), len(errors)) if errors else (None, 0)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("models", nargs="+", help="slug:family pairs; use only audited cohorts")
    args = parser.parse_args()
    families = dict(m.split(":", 1) for m in args.models)
    if len(families) < 3:
        parser.error("at least three checkpoints are required for exploration")
    rows, fingerprints = [], []
    for m in families:
        cohort, fingerprint = observations(args.results, m)
        rows.extend(cohort)
        fingerprints.append(fingerprint)
    if any(fp != fingerprints[0] for fp in fingerprints[1:]):
        raise ValueError("inconsistent frozen inputs, scorers, or quality environment")
    for label, groups in (("checkpoint", {m:m for m in families}), ("family", families)):
        print(f"Leave-one-{label}-out (development data, MAE percentage points)")
        for suite in ("all", *SUITES):
            print(suite, " ".join(f"{o}/{f}={v:.3f} (n={n})" if v is not None else f"{o}/{f}=NA" for (o,f),(v,n) in evaluate(rows, groups, suite).items()))


if __name__ == "__main__":
    main()
