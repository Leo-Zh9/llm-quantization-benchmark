"""Exploratory family-held-out prediction of individual reference-pass losses."""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

from .predict import QUANTS, SUITES, observations, outcomes


def item_difficulty(ref, families, model, suite, item, pool):
    groups = defaultdict(list)
    for m in pool:
        if families[m] != families[model]:
            groups[families[m]].append(ref[m, suite][item])
    if not groups:
        raise ValueError("no other reference families")
    return 1 - mean(mean(v) for v in groups.values())


def examples(ref, quant, families, models, pool):
    rows = []
    for m in models:
        for s in SUITES:
            for item, passed in ref[m, s].items():
                if not passed:
                    continue
                x = item_difficulty(ref, families, m, s, item, pool)
                for q in QUANTS:
                    rows.append((m, s, q, item, x, int(not quant[m, s, q][item])))
    return rows


def fit(train):
    groups = defaultdict(list)
    for _, s, q, _, x, y in train:
        groups[s, q].append((x, y))
    centers = {k: (mean(x for x, _ in v), mean(y for _, y in v))
               for k, v in groups.items()}
    num = sum((x - centers[s, q][0]) * (y - centers[s, q][1])
              for _, s, q, _, x, y in train)
    den = sum((x - centers[s, q][0]) ** 2 for _, s, q, _, x, y in train)
    return centers, num / den if den else 0


def predict(row, centers, slope):
    _, s, q, _, x, _ = row
    xc, baseline = centers[s, q]
    return baseline, max(0, min(1, baseline + slope * (x - xc)))


def average(scores):
    return tuple(mean(row[i] for row in scores) for i in (0, 1))


def evaluate(ref, quant, families):
    by_family, by_suite = {}, defaultdict(list)
    for family in sorted(set(families.values())):
        training = [m for m in families if families[m] != family]
        held_out = [m for m in families if families[m] == family]
        centers, slope = fit(examples(ref, quant, families, training, training))
        test = examples(ref, quant, families, held_out, training)
        by_config = defaultdict(list)
        for row in test:
            m, s, q, _, _, y = row
            baseline, adjusted = predict(row, centers, slope)
            errors = ((baseline - y) ** 2, (adjusted - y) ** 2)
            by_config[m, q].append(errors)
            by_suite[s].append(errors)
        scores = [average(v) for v in by_config.values()]
        by_family[family] = {"slope": slope, "n": len(test), "scores": scores}
    return by_family, by_suite


def load(root, families):
    ref, quant, fingerprints = {}, {}, []
    for model in families:
        _, fingerprint = observations(root, model)
        fingerprints.append(fingerprint)
        for s in SUITES:
            p = root / model / "quality/items"
            ref[model, s] = outcomes(p / "BF16" / f"{s}.jsonl")
            for q in QUANTS:
                quant[model, s, q] = outcomes(p / q / f"{s}.jsonl")
    if any(f != fingerprints[0] for f in fingerprints):
        raise ValueError("inconsistent frozen inputs, scorers, or quality environment")
    return ref, quant


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("models", nargs="+", help="slug:family pairs, audited serial cohorts only")
    args = parser.parse_args()
    families = dict(m.split(":", 1) for m in args.models)
    if len(set(families.values())) < 3:
        parser.error("at least three independent families are required")
    ref, quant = load(args.results, families)
    by_family, by_suite = evaluate(ref, quant, families)
    fmt = lambda score: " ".join(f"{v:.6f}" for v in score)
    print("Brier score: suite/format baseline, + item difficulty (lower is better)")
    for family, row in by_family.items():
        print(family, row["n"], f"slope={row['slope']:.4f}", fmt(average(row["scores"])))
    print("equal config", fmt(average([s for v in by_family.values() for s in v["scores"]])))
    print("equal family", fmt(average([average(v["scores"]) for v in by_family.values()])))
    for s in SUITES:
        print(s, len(by_suite[s]), fmt(average(by_suite[s])))


if __name__ == "__main__":
    main()
