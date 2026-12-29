"""Equal-length prefill/decode microbenchmark arithmetic on fixed public cohorts."""
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from qrc.noncoding_loss_overlap import PINNED as PUBLISHER_PINNED
from qrc.noncoding_scores import verify_archive

FORMATS = ("BF16", "Q5_K_M", "Q4_K_M")
PAIRS = (("BF16", "Q4_K_M"), ("BF16", "Q5_K_M"), ("Q5_K_M", "Q4_K_M"))
OUTPUTS = (1, 10, 100, 1000)
PROMPT = 1000
BUILD = "b13350 (557d16642)"
# Exact published speed JSON bytes; no historical response files are read.
SERIAL_PINNED = (
    ("gemma-4-e2b-it", (
        "9e605d5138d2a8eebce52d49eb3b61f40780eb8acaffae198446ba886a58ec79",
        "b1965eaac165ad716e9a5c255e09a260af8c9e33cb1f7e4909e579ac9fd4dd3b",
        "b9e673865e77a2723446076146d51bd616ee9167c9f4f7edc0460975bcdeaf86",
    )),
    ("gemma-4-e4b-it", (
        "c4707542cce8b192c1990a15466f23da8ec492f33c507a7fd26d10df96dcf3e5",
        "7042be40ca5d8ddc30bbaca2c3b525dc5211227aaffdeed51b0540ba4bfb3893",
        "a6bf391fde2681168648918b21f46e05fa99560f2529a2c45f65727dc1591e64",
    )),
    ("llama-3.2-3b-instruct", (
        "d13a80ccf37960e7f213b1deb75b9183cde8369540eceeff103f65fd7a8a7c05",
        "fc6f0e1b73b45a80dca7a6fcf49c1c23d557bdff9baa2566bd5ba2f0fb111d20",
        "44267c24f0ffc1eaebad8afd9d229bae72e5b45663a503806eaf9cb4a0620d4d",
    )),
    ("ministral-3-3b-instruct-2512", (
        "79bb985dab4ca8920e47cd7ef449acef6d6d5abf68754cbe8bad2dd045a3e941",
        "5db43ad739da546f175bdf8dee1f2b0bd94d707757160bf1b71f22e8712745ec",
        "5f77c731e9d2ac0d73e2bd06833be7416cca1c69205c129b78454d255882cd1a",
    )),
    ("qwen3.5-2b", (
        "0839b396703b143db586e7efc49e6d56659569fc396d7fa1dc5e1f07b8256eea",
        "613a1ed0a568a9e05e587c2065a4f781c60f9723c7e4488ed103ab73cc510b06",
        "f3ece606b20631082fe0140ef7835d031828afe523e9a355642658ff060df02b",
    )),
    ("qwen3.5-4b-serial", (
        "f6639a232b11e020a548253e6c0f52fe8c43d32d030475a7faa2b2c9c96831a9",
        "2c5248aa749219e478005e8c4447cc6f417c4064ba5a35915a495241e3827587",
        "a37b8229c592f97e0f586fdf6634399cfbd6e4aa0792c1cb8f631dd7678b1d34",
    )),
)


def number(value):
    if type(value) not in (int, float):
        raise ValueError("expected published numeric metric")
    return Fraction(str(value))


@dataclass(frozen=True)
class Rates:
    pp: Fraction
    tg: Fraction
    pp_sd: Fraction
    tg_sd: Fraction

    def __post_init__(self):
        if min(self.pp, self.tg) <= 0 or min(self.pp_sd, self.tg_sd) < 0:
            raise ValueError("invalid microbenchmark rates")

    @classmethod
    def from_bench(cls, bench):
        if (type(bench) is not dict or set(bench) != {
                "ngl", "pp512", "tg128", "pp512_sd", "tg128_sd"}
                or type(bench["ngl"]) is not int or bench["ngl"] != 99):
            raise ValueError("unexpected benchmark recipe")
        return cls(*(number(bench[k]) for k in ("pp512", "tg128", "pp512_sd", "tg128_sd")))

    def corners(self):
        if self.pp <= self.pp_sd or self.tg <= self.tg_sd:
            raise ValueError("nonpositive rate in one-SD sensitivity rectangle")
        return tuple((self.pp + i*self.pp_sd, self.tg + j*self.tg_sd)
                     for i, j in product((-1, 1), repeat=2))


def load(root):
    """Verify exact inputs before reading only published aggregate rates."""
    cohorts = {"Original six-suite serial": {}, "Five-suite publisher ladders": {}}
    for model, digests in SERIAL_PINNED:
        result = {}
        identity = None
        for quant, digest in zip(FORMATS, digests, strict=True):
            path = root / "results" / model / "speed" / "tesla-t4" / f"{quant}.json"
            raw = path.read_bytes()
            if sha256(raw).hexdigest() != digest:
                raise ValueError("historical speed receipt differs")
            doc = json.loads(raw)
            if (doc["quant"] != quant or doc["gpu"]["name"] != "Tesla T4"
                    or doc["llama_cpp"] != BUILD):
                raise ValueError("historical speed settings differ")
            current = (doc["model"], doc["revision"], doc["gpu"], doc["llama_cpp"])
            if identity is None:
                identity = current
            elif identity != current:
                raise ValueError("historical model or device metadata differs")
            result[quant] = Rates.from_bench(doc["bench"])
        cohorts["Original six-suite serial"][model] = result
    # The earlier overlap study pins precisely the three publisher ladders;
    # it excludes controlled Qwen and the six-suite cohorts.
    for _, cohort, commit, tree, digest in PUBLISHER_PINNED:
        raw = (root / "noncoding-scores" / f"{cohort}-scores.zip").read_bytes()
        if sha256(raw).hexdigest() != digest:
            raise ValueError("five-suite score archive differs")
        summary = verify_archive(raw, cohort, commit, tree)
        if (summary["build"] != BUILD or summary["provenance"]["gpu"]["name"] != "Tesla T4"
                or summary["role_order"] != ["BF16", "Q8_0", "Q5_K_M", "Q4_K_M"]):
            raise ValueError("five-suite speed settings differ")
        roles = dict(zip(summary["role_order"], summary["provenance"]["roles"], strict=True))
        cohorts["Five-suite publisher ladders"][cohort.removesuffix("-noncoding-v1")] = {
            quant: Rates.from_bench(roles[quant]["bench"]) for quant in FORMATS}
    return cohorts


def phase(a, b):
    """Exact relative phase costs; b is the candidate, a the comparator."""
    d_p = Fraction(1)/b[0] - Fraction(1)/a[0]
    d_t = Fraction(1)/b[1] - Fraction(1)/a[1]
    if d_p == d_t == 0:
        return "tie", None
    if d_p <= 0 and d_t <= 0:
        return "candidate", None
    if d_p >= 0 and d_t >= 0:
        return "comparator", None
    # Strictly opposite signs; d_t is nonzero and crossing is positive.
    threshold = -PROMPT*d_p/d_t
    return ("above" if d_t < 0 else "below"), threshold


def estimate(rates, tokens):
    return Fraction(PROMPT)/rates[0] + Fraction(tokens)/rates[1]


def compare(a, b):
    rates_a, rates_b = (a.pp, a.tg), (b.pp, b.tg)
    kind, threshold = phase(rates_a, rates_b)
    try:
        corners = tuple(product(a.corners(), b.corners()))
    except ValueError:
        corners = ()
    sensitivity = None
    stable_range = None
    if corners:
        phases = [phase(x,y) for x,y in corners]
        labels = {label for label, _ in phases}
        sensitivity = next(iter(labels)) if len(labels) == 1 else "ambiguous"
        if sensitivity in ("above", "below"):
            # A common strict crossover orientation at all corner points
            # excludes either cost difference crossing zero in the rectangle.
            crossing = [value for _, value in phases]
            stable_range = (min(crossing), max(crossing))
    scenarios = {}
    for tokens in OUTPUTS:
        seconds_a, seconds_b = estimate(rates_a, tokens), estimate(rates_b, tokens)
        ratio = seconds_a/seconds_b
        bounds = None
        if corners:
            ratios = [estimate(x,tokens)/estimate(y,tokens) for x,y in corners]
            bounds = min(ratios), max(ratios)
        scenarios[tokens] = (seconds_a, seconds_b, ratio, bounds)
    return {
        "prefill": (b.pp > a.pp) - (b.pp < a.pp),
        "decode": (b.tg > a.tg) - (b.tg < a.tg),
        "phase": kind, "threshold": threshold, "sd_phase": sensitivity,
        "sd_threshold": stable_range, "scenarios": scenarios,
    }


def analyze(cohorts):
    return {label: {model: {f"{a} → {b}": compare(rates[a], rates[b]) for a,b in PAIRS}
                    for model, rates in models.items()} for label,models in cohorts.items()}


def fmt(value, digits=2):
    return f"{float(value):.{digits}f}"


def phase_text(kind, threshold):
    if kind in ("above", "below"):
        return f"Candidate faster {kind} {fmt(threshold, 3)}"
    return {"candidate": "Candidate dominates", "comparator": "Comparator dominates",
            "tie": "Identical phase rates", "ambiguous": "Ambiguous", None: "Unavailable"}[kind]


def render(result):
    lines = []
    for group, models in result.items():
        lines += [f"### {group}", "",
                  "| Checkpoint | Comparator → candidate | Prefill / decode | Point phase | One-SD phase |",
                  "|---|---|---|---|---|"]
        signs = {-1: "slower", 0: "equal", 1: "faster"}
        for model, pairs in models.items():
            for pair, row in pairs.items():
                d = row["sd_threshold"]
                sd = (f"Candidate faster {row['sd_phase']} {fmt(d[0],3)}–{fmt(d[1],3)}" if d
                      else phase_text(row["sd_phase"], None))
                lines.append(f"| {model} | {pair} | {signs[row['prefill']]} / {signs[row['decode']]} | "
                             f"{phase_text(row['phase'], row['threshold'])} | {sd} |")
        lines += ["", "| Checkpoint | Comparator → candidate | 1 | 10 | 100 | 1,000 |",
                  "|---|---|---|---|---|---|"]
        for model, pairs in models.items():
            for pair,row in pairs.items():
                values=[]
                for a,b,ratio,bounds in row["scenarios"].values():
                    interval = f" [{fmt(bounds[0],3)}, {fmt(bounds[1],3)}]" if bounds else " [NA]"
                    # Preserve exact equality distinction even when rounding
                    # both values to the same display decimal.
                    winner = ("C" if bounds[0] > 1 else "R" if bounds[1] < 1
                              else "?" if bounds != (1,1) else "=") if bounds else "?"
                    values.append(f"{fmt(a,3)}→{fmt(b,3)} / {fmt(ratio,3)}{interval} {winner}")
                lines.append(f"| {model} | {pair} | " + " | ".join(values) + " |")
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    print(render(analyze(load(Path(".")))))
