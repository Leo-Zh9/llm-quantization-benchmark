"""Reproduce size comparisons and frozen holdouts using published outcomes only."""
import csv
import json
import random
from statistics import mean

from . import holdout, predict, scores
from .config import ROOT

TRAIN = {
    "gemma-4-e2b-it": "gemma", "gemma-4-e4b-it": "gemma",
    "llama-3.2-3b-instruct": "llama", "ministral-3-3b-instruct-2512": "ministral",
    "qwen3.5-2b": "qwen", "qwen3.5-4b-serial": "qwen",
}
HOLDOUT = {"granite-4.0-h-micro": "granite", "lfm2.5-1.2b-instruct": "liquid"}
SIZE_MODELS = ["qwen3.5-0.8b", "qwen3.5-2b", "qwen3.5-4b-serial",
               "granite-4.0-h-1b", "granite-4.0-h-micro"]
FORMATS = ("BF16", *predict.QUANTS)
PAIRS = [(SIZE_MODELS[0], SIZE_MODELS[1]), (SIZE_MODELS[1], SIZE_MODELS[2]),
         (SIZE_MODELS[0], SIZE_MODELS[2]), (SIZE_MODELS[3], SIZE_MODELS[4])]


def load(root=ROOT):
    scores.validate(root / "scores")
    meta = json.loads((root / "scores/manifest.json").read_text())
    ids = scores.frozen_ids()
    rows, metrics = {}, {}
    for model in meta["models"]:
        m = model["slug"]
        for v, q in enumerate(model["variants"]):
            vals = [{} for _ in ids]
            with scores.path_for(root / "scores", model["model_id"], v).open() as f:
                for row in csv.DictReader(f):
                    s, i = int(row["suite_id"]), int(row["item_index"])
                    vals[s][ids[s][i]] = row["ok"] == "1"
            rows[m, q] = dict(zip(scores.SUITES, vals))
        for r in meta["summary"]:
            if r["model_id"] == model["model_id"]:
                metrics[m, model["variants"][r["variant_id"]]] = r["metrics"]
    for m in TRAIN:
        _, fp = predict.observations(root / "results", m)
        if fp != (meta["input_sha256"], meta["scoring_sha256"],
                  {"gpu": meta["gpu"], "llama_cpp": meta["llama_cpp"]}):
            raise ValueError(f"{m}: cohort mismatch")
        for q in FORMATS:
            p = root / "results" / m
            rows[m, q] = {}
            for s, expected in zip(scores.SUITES, ids):
                actual = predict.outcomes(p / "quality/items" / q / f"{s}.jsonl")
                if set(actual) != set(expected):
                    raise ValueError(f"{m}/{q}/{s}: fixture mismatch")
                rows[m, q][s] = {i: actual[i] for i in expected}
            quality = predict.read_json(p / "quality" / f"{q}.json")
            speed = predict.read_json(p / "speed/tesla-t4" / f"{q}.json")
            if speed["bench"]["ngl"] != 99 or not all(x["fits"] for x in speed["vram"].values()):
                raise ValueError(f"{m}/{q}: incomplete offload")
            metrics[m, q] = {**quality["kld"], "tg128": speed["bench"]["tg128"],
                             **{f"vram_{n}_mib": speed["vram"][str(n)]["total_mib"]
                                for n in (8192, 32768)}}
    return rows, metrics


def macro(rows):
    return 100 * mean(sum(v.values()) / len(v) for v in rows.values())


def effects(ref, quant):
    return [[int(quant[s][i]) - int(v) for i, v in ref[s].items()] for s in scores.SUITES]


def bootstrap(a, b, draws=4000, seed=20261228):
    """Paired suite-stratified resampling of macro-delta contrast, in pp."""
    diffs = [[x-y for x, y in zip(s, t, strict=True)] for s, t in zip(a, b, strict=True)]
    rng = random.Random(seed)
    samples = sorted(100 * mean(sum(s[rng.randrange(len(s))] for _ in s) / len(s)
                               for s in diffs) for _ in range(draws))
    return 100 * mean(mean(s) for s in diffs), samples[int(draws * .025)], samples[int(draws * .975)]


def observations(rows, metrics, m):
    result = []
    ref = rows[m, "BF16"]
    anchor = metrics[m, "Q8_0"]
    for q in predict.QUANTS:
        kv = metrics[m, q]
        features = {"kl": predict.log_ratio(kv["kld_mean"], anchor["kld_mean"]),
                    "disagreement": predict.log_ratio(100-kv["same_top_p"], 100-anchor["same_top_p"])}
        losses = passed = 0
        deltas = []
        for s in scores.SUITES:
            a, b = ref[s], rows[m, q][s]
            lost, gained = sum(a[i] and not b[i] for i in a), sum(not a[i] and b[i] for i in a)
            n = sum(a.values())
            losses += lost
            passed += n
            deltas.append(100*(gained-lost)/len(a))
            result.append({"model": m, "suite": s, "quant": q,
                           "loss": 100*lost/n if n else None, "delta": deltas[-1], **features})
        result.append({"model": m, "suite": "all", "quant": q,
                       "loss": 100*losses/passed if passed else None, "delta": mean(deltas), **features})
    return result


def main():
    rows, metrics = load()
    for m in SIZE_MODELS:
        for q in FORMATS:
            a, b = rows[m, "BF16"], rows[m, q]
            lost = sum(v and not b[s][i] for s in a for i, v in a[s].items())
            gained = sum(not v and b[s][i] for s in a for i, v in a[s].items())
            k = metrics[m, q]
            print(m, q, f"{macro(b):.2f} {macro(b)-macro(a):+.2f}",
                  lost, gained, f"{k['vram_8192_mib']/1024:.2f}/{k['vram_32768_mib']/1024:.2f}",
                  k["tg128"])
            if q == "Q4_K_M":
                print("Q4 suite deltas:", " ".join(f"{100*mean(s):+.2f}" for s in effects(a,b)))
    for a, b in PAIRS:
        for q in predict.QUANTS:
            print(a, b, q, *(f"{x:.3f}" for x in bootstrap(
                effects(rows[a,"BF16"],rows[a,q]), effects(rows[b,"BF16"],rows[b,q]))))
    training = [r for m in TRAIN for r in observations(rows, metrics, m)]
    ref = {(m,s): rows[m,"BF16"][s] for m in (*TRAIN,*HOLDOUT) for s in scores.SUITES}
    quant = {(m,s,q): rows[m,q][s] for m in (*TRAIN,*HOLDOUT) for s in scores.SUITES for q in predict.QUANTS}
    for m, family in HOLDOUT.items():
        test = observations(rows, metrics, m)
        for suite in ("all", *predict.SUITES):
            for target in ("loss", "delta"):
                predictions, errors = holdout.aggregate_errors(training, test, suite, target)
                print(m, suite, target, "predictions", predictions, "MAE pp", errors)
        item = holdout.item_errors(ref, quant, TRAIN, {m: family})
        print(m, "Brier", item["equal_config"], "suite", item["by_suite"],
              "configuration", item["by_config"])


if __name__ == "__main__":
    main()
