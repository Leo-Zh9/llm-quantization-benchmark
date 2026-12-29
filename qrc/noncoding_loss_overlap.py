"""Fixed-item loss overlap across three five-suite ladders."""
import json
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
from io import BytesIO
from itertools import combinations
from math import comb
from pathlib import Path
from zipfile import ZipFile

from qrc.noncoding_scores import EXAONE, NEMOTRON, QWEN, read_csv, verify_archive

PINNED = (
    ("Qwen", QWEN, "336d8432b351bf72d9f66421239345f94e17347e",
     "d7d08f83557a0edd6b6161ec7d78a671a8ce27b2",
     "48c696f5cbb2b21b6f4fbd5f924dd72e079999fb40f5e2f3db8710aff036f92b"),
    ("EXAONE", EXAONE, "23ad8da17761f7accf2a0aefb0f8b8cff65ff22d",
     "145f539398cbf33714dd75cd6404e7d5553d7fbb",
     "6d57bdd774e729972604aeb32575e7440405ec723a4d797eaa1b8c3c2542c08b"),
    ("Nemotron", NEMOTRON, "a761b5ccc799e2e618107d42b6508c9b5a472101",
     "8e1e888be769ecb29070f24ce72f8f653fd80a98",
     "27f84f067b9757de3c5466539c6d424cb00733d7658a70c85a0c79db996093b4"),
)
SUITES = ("Math", "Reasoning", "Long ctx", "Tools", "Instruction")
MATCH_KEYS = ("inputs", "scorers", "protocol_commit", "protocol_tree", "build",
              "included_suites", "excluded_suites", "suite_counts", "task", "role_order")


def load(root):
    """Verify the exact source and bytes before aligning numeric score rows."""
    data = {}
    reference = None
    for label, cohort, commit, tree, digest in PINNED:
        raw = (root / f"{cohort}-scores.zip").read_bytes()
        if sha256(raw).hexdigest() != digest:
            raise ValueError("unexpected archive digest")
        info = verify_archive(raw, cohort, commit, tree)
        common = {k: info[k] for k in MATCH_KEYS}
        if reference is None:
            reference = common
        elif common != reference:
            raise ValueError("incompatible score archive protocol")
        with ZipFile(BytesIO(raw)) as z:
            data[label] = [read_csv(z.read(f"{i}.csv")) for i in (0, 2, 3)]
    return data


def counts(ref_a, quant_a, ref_b, quant_b):
    """Condition on items correct in both references."""
    n = a = b = o = 0
    for ra, qa, rb, qb in zip(ref_a, quant_a, ref_b, quant_b, strict=True):
        if ra and rb:
            n += 1
            a += not qa
            b += not qb
            o += not qa and not qb
    return n, a, b, o


def summarize(n, a, b, o, expected):
    return {
        "n": n, "a": a, "b": b, "o": o,
        "expected": expected,
        "excess": o - expected if expected is not None else None,
        "jaccard": Fraction(o, a + b - o) if a + b > o else None,
    }


def upper_tail(rows):
    """Convolve conditional hypergeometric distributions within a pair."""
    distribution = {0: Fraction(1)}
    for n, a, b, _ in rows:
        denominator = comb(n, b)
        next_dist = defaultdict(Fraction)
        for k in range(max(0, a+b-n), min(a, b)+1):
            weight = Fraction(comb(a, k)*comb(n-a, b-k), denominator)
            for total, probability in distribution.items():
                next_dist[total+k] += probability * weight
        distribution = next_dist
    observed = sum(row[3] for row in rows)
    return sum((p for k, p in distribution.items() if k >= observed), Fraction(0))


def compare(a, b, index):
    rows = [counts(ra, qa, rb, qb)
            for ra, qa, rb, qb in zip(a[0], a[index], b[0], b[index], strict=True)]
    by_suite = [summarize(n, x, y, o, Fraction(x*y,n) if n else None)
                for n, x, y, o in rows]
    sums = [sum(x) for x in zip(*rows)]
    expected = (sum(row["expected"] for row in by_suite if row["expected"] is not None)
                if sums[0] else None)
    return {"suites": dict(zip(SUITES, by_suite, strict=True)),
            "total": summarize(*sums, expected),
            "conditional_tail": upper_tail(rows) if sums[0] else None}


def analyze(data):
    out = {}
    for label, index in (("Q4_K_M", 2), ("Q5_K_M", 1)):
        pairs = {f"{x}–{y}": compare(data[x], data[y], index)
                 for x, y in combinations(("Qwen", "EXAONE", "Nemotron"), 2)}
        out[label] = pairs
    # Only the two fixed prospective Q4 Nemotron pairs form this adjustment family.
    q4 = out["Q4_K_M"]
    keys = ("Qwen–Nemotron", "EXAONE–Nemotron")
    if all(q4[k]["conditional_tail"] is not None for k in keys):
        first, second = sorted(keys, key=lambda k: q4[k]["conditional_tail"])
        p1, p2 = q4[first]["conditional_tail"], q4[second]["conditional_tail"]
        q4[first]["holm"] = min(1, 2*p1)
        q4[second]["holm"] = min(1, max(2*p1, p2))
    return out


if __name__ == "__main__":
    print(json.dumps(analyze(load(Path("noncoding-scores"))), default=float, indent=2))
