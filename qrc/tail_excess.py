"""Development-only tail-divergence test; no new-family outcomes are loaded."""
import json
from statistics import mean

from . import predict
from .config import RESULTS
from .size_evidence import TRAIN

FEATURES = (None, "kl", "tail_excess")
TARGETS = ("loss", "delta")


def tail_excess(kld, anchor):
    """Excess growth of the 99th percentile beyond mean KL, relative to Q8."""
    return (predict.log_ratio(kld["kld_p99"], anchor["kld_p99"])
            - predict.log_ratio(kld["kld_mean"], anchor["kld_mean"]))


def development(root=RESULTS):
    """Only the six original serial checkpoints; no score-only cohort reader."""
    rows = []
    shared = None
    shared_kl_env = None
    for slug in TRAIN:
        observations, fingerprint = predict.observations(root, slug)
        if shared is not None and fingerprint != shared:
            raise ValueError("inconsistent frozen inputs, scorers, or quality environment")
        shared = fingerprint
        quality = root / slug / "quality"
        ref = predict.read_json(quality / "BF16.json")
        kl_env = ref["kld_env"]
        if shared_kl_env is not None and kl_env != shared_kl_env:
            raise ValueError("inconsistent frozen KL environment")
        if kl_env != {**ref["tasks_env"], "chunks": 40}:
            raise ValueError("unexpected frozen KL protocol")
        shared_kl_env = kl_env
        anchor = predict.read_json(quality / "Q8_0.json")["kld"]
        features = {q: tail_excess(predict.read_json(quality / f"{q}.json")["kld"], anchor)
                    for q in predict.QUANTS}
        rows.extend({**row, "tail_excess": features[row["quant"]]} for row in observations)
    return rows


def evaluate(rows):
    """Same leave-one-family-out mean absolute error as the frozen predictors."""
    if {r["model"] for r in rows} != set(TRAIN):
        raise ValueError("development split differs from the frozen training set")
    results = {}
    for suite in ("all", *predict.SUITES):
        for target in TARGETS:
            valid = [r for r in rows if r["suite"] == suite and r[target] is not None]
            predictions = []
            for family in sorted(set(TRAIN.values())):
                train = [r for r in valid if TRAIN[r["model"]] != family]
                test = [r for r in valid if TRAIN[r["model"]] == family]
                if not train or not test or set(r["quant"] for r in train) != set(predict.QUANTS):
                    continue
                estimated = {feature or "format": predict.estimate(train, test, target, feature)
                             for feature in FEATURES}
                for i, row in enumerate(test):
                    predictions.append({"model": row["model"], "quant": row["quant"],
                                        "family": family, "observed": row[target],
                                        **{key: values[i] for key, values in estimated.items()}})
            errors = {key: mean(abs(p[key] - p["observed"]) for p in predictions)
                      for key in ("format", "kl", "tail_excess")} if predictions else {}
            results[f"{suite}/{target}"] = {"predictions": predictions, "mae_pp": errors}
    return results


def frozen_fit(rows):
    """Expose the full six-checkpoint fit without reading a prospective test."""
    if {r["model"] for r in rows} != set(TRAIN):
        raise ValueError("development split differs from the frozen training set")
    result = {}
    for suite in ("all", *predict.SUITES):
        for target in TARGETS:
            train = [r for r in rows if r["suite"] == suite and r[target] is not None]
            fitted = {}
            for feature in FEATURES:
                centers = {q: mean(r[feature] for r in train if r["quant"] == q)
                           for q in predict.QUANTS} if feature else {}
                probes = [{"quant": q, **({feature: centers[q]} if feature else {})} for q in predict.QUANTS]
                means = predict.estimate(train, probes, target, feature)
                # One unit above its center recovers the shared residual slope.
                slope = (predict.estimate(train, [{**probes[0], feature: centers[predict.QUANTS[0]] + 1}],
                                          target, feature)[0] - means[0]) if feature else 0
                fitted[feature or "format"] = {"means": dict(zip(predict.QUANTS, means)),
                                               "centers": centers, "slope": slope}
            result[f"{suite}/{target}"] = fitted
    return result


def red_flags(observed, predicted, target, suite):
    """Fixed false-negative/signed-error diagnostics, not fitted thresholds."""
    if target == "delta" and suite == "all":
        severe = observed <= -5 and predicted > -5
    elif target == "loss" and suite != "all":
        severe = observed >= 20 and predicted < 20
    else:
        severe = False
    return {"severe_false_negative": severe,
            "sign_reversal": target == "delta" and observed * predicted < 0}


def main():
    rows = development()
    print(json.dumps({"training": TRAIN, "development_only": True,
                      "results": evaluate(rows), "frozen_fit": frozen_fit(rows)}, indent=2))


if __name__ == "__main__":
    main()
