"""Read archived responses without executing generated code or changing scores."""
import argparse
import json
from collections import Counter
from pathlib import Path

from . import suites


def full_text(row):
    if "content_chars" in row:
        if row["content_chars"] != len(row["content"]):
            raise ValueError("response length does not match archive")
        return True
    return len(row["content"]) < 1500


def math_explicit_none(it, row):
    got = suites._number(suites.final_answer(row["content"]))
    if got is None:
        got = suites._number(row["content"])
    return got is not None and abs(got - float(it["answer"])) < 1e-6


def exact_code(it, row):
    return row["content"].strip() == it["needles"][it["ask"]]["code"]


def literal_tools(it, row):
    original = suites._sval
    suites._sval = lambda s: str(s).strip().casefold()
    try:
        return suites.tools_score(it, row)
    finally:
        suites._sval = original


def audit(root, models):
    alternatives = {"math": math_explicit_none, "longctx": exact_code, "tools": literal_tools}
    tasks = {s: {it["id"]: it for it in suites.load(s)} for s in alternatives}
    total = Counter()
    for slug in models:
        for path in sorted((root / slug / "quality/items").iterdir()):
            counts = Counter()
            for suite, alternative in alternatives.items():
                rows = [json.loads(line) for line in (path / f"{suite}.jsonl").read_text().splitlines()]
                if len(rows) != len(tasks[suite]) or {r["id"] for r in rows} != tasks[suite].keys():
                    raise ValueError(f"{slug}/{path.name}/{suite}: incomplete or mismatched items")
                original = getattr(suites, f"{suite}_score")
                for row in rows:
                    if row.get("error") or row["content"].startswith("ERROR:"):
                        raise ValueError("request error")
                    item = tasks[suite][row["id"]]
                    counts[suite, "rows"] += 1
                    # Tool-scoring uses the complete structured calls, not response text.
                    if suite != "tools" and not full_text(row):
                        counts[suite, "possible_suffix_only"] += 1
                        if original(item, row) != row["ok"]:
                            counts[suite, "suffix_disagrees"] += 1
                        continue
                    if original(item, row) != row["ok"]:
                        raise ValueError(f"{slug}/{path.name}/{suite}/{row['id']}: score disagrees")
                    revised = alternative(item, row)
                    if revised != row["ok"]:
                        counts[suite, "lost" if row["ok"] else "gained"] += 1
            total.update(counts)
            yield slug, path.name, counts
    yield "total", "", total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("models", nargs="+")
    args = parser.parse_args()
    for model, quant, counts in audit(args.root, args.models):
        print(model, quant, " ".join(f"{s}:{k}={v}" for (s, k), v in sorted(counts.items())))


if __name__ == "__main__":
    main()
