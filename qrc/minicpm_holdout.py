"""Retrospective MiniCPM test of the unchanged independent-family predictors."""
import json

from . import holdout, predict, scores, size_evidence

CHECKPOINT = "minicpm5-1b"
TESTS = {**size_evidence.HOLDOUT, CHECKPOINT: "minicpm"}


def evaluate():
    # size_evidence.load reads published booleans, fixture IDs and numeric metrics.
    # The six training checkpoints and shared formats remain exactly the frozen set.
    rows, metrics = size_evidence.load()
    training = size_evidence.TRAIN
    train = [r for model in training
             for r in size_evidence.observations(rows, metrics, model)]
    ref = {(m, s): rows[m, "BF16"][s] for m in (*training, *TESTS)
           for s in scores.SUITES}
    quant = {(m, s, q): rows[m, q][s] for m in (*training, *TESTS)
             for s in scores.SUITES for q in predict.QUANTS}
    # Each checkpoint is evaluated separately with the same development fit.
    result = {}
    for model, family in TESTS.items():
        test = size_evidence.observations(rows, metrics, model)
        aggregate = {}
        for suite in ("all", *predict.SUITES):
            for target in ("loss", "delta"):
                predictions, errors = holdout.aggregate_errors(train, test, suite, target)
                aggregate[f"{suite}/{target}"] = {
                    "predictions": predictions, "mae_pp": errors}
        result[model] = {
            "aggregate": aggregate,
            "item_loss": holdout.item_errors(ref, quant, training, {model: family})}
    return {"training": training, "test": TESTS, "results": result}


def main():
    print(json.dumps(evaluate(), indent=2))


if __name__ == "__main__":
    main()
