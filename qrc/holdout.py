"""Evaluate fixed development predictors against a separate model family."""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

from . import item_risk, predict


def validate_groups(training, held_out):
    if set(training) & set(held_out):
        raise ValueError("checkpoint appears in both groups")
    if set(training.values()) & set(held_out.values()):
        raise ValueError("training and held-out families overlap")
    if len(set(training.values())) < 3 or not held_out:
        raise ValueError("need at least three training families and a held-out family")
    return {**training, **held_out}


def aggregate_errors(train, test, suite, outcome):
    train = [r for r in train if r["suite"] == suite and r[outcome] is not None]
    test = [r for r in test if r["suite"] == suite and r[outcome] is not None]
    if not test or {r["quant"] for r in train} != set(predict.QUANTS):
        return [], {}
    predictions = {f or "format": predict.estimate(train, test, outcome, f)
                   for f in (None, "kl", "disagreement")}
    errors = {f: mean(abs(p - r[outcome]) for p, r in zip(ps, test))
              for f, ps in predictions.items()}
    rows = [{"model": r["model"], "quant": r["quant"], "observed": r[outcome],
             **{f: ps[i] for f, ps in predictions.items()}}
            for i, r in enumerate(test)]
    return rows, errors


def item_errors(ref, quant, training, held_out):
    families = validate_groups(training, held_out)
    train = item_risk.examples(ref, quant, families, training, training)
    centers, slope = item_risk.fit(train)
    test = item_risk.examples(ref, quant, families, held_out, training)
    configs, suites = defaultdict(list), defaultdict(list)
    for row in test:
        m, s, q, _, _, y = row
        baseline, adjusted = item_risk.predict(row, centers, slope)
        errors = ((baseline - y) ** 2, (adjusted - y) ** 2)
        configs[m, q].append(errors)
        suites[s].append(errors)
    return {"slope": slope, "n": len(test),
            "equal_config": item_risk.average([item_risk.average(v) for v in configs.values()]),
            "by_suite": {s: {"n": len(v), "brier": item_risk.average(v)}
                         for s, v in suites.items()},
            "by_config": {f"{m}/{q}": {"n": len(v), "brier": item_risk.average(v)}
                          for (m, q), v in configs.items()}}


def evaluate(root, training, held_out):
    families = validate_groups(training, held_out)
    train, test, fingerprints = [], [], []
    for model in families:
        rows, fingerprint = predict.observations(root, model)
        (train if model in training else test).extend(rows)
        fingerprints.append(fingerprint)
    if any(fp != fingerprints[0] for fp in fingerprints[1:]):
        raise ValueError("inconsistent frozen inputs, scorers, or quality environment")
    aggregate = {}
    for suite in ("all", *predict.SUITES):
        for target in ("loss", "delta"):
            rows, errors = aggregate_errors(train, test, suite, target)
            aggregate[f"{suite}/{target}"] = {"predictions": rows, "mae_pp": errors}
    ref, quant = item_risk.load(root, families)
    return {"training": training, "held_out": held_out, "aggregate": aggregate,
            "item_loss": item_errors(ref, quant, training, held_out)}


def main():
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--training", nargs="+", required=True, help="slug:family pairs")
    parser.add_argument("--holdout", nargs="+", required=True, help="slug:family pairs")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.results, dict(s.split(":", 1) for s in args.training),
                              dict(s.split(":", 1) for s in args.holdout)), indent=2))


if __name__ == "__main__":
    main()
