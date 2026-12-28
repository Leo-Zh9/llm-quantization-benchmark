"""Prospective precision planning from the frozen score-only cohort."""
from math import ceil, sqrt
from pathlib import Path

from .score_retention import INDEPENDENT, MODELS, QUANTS, load, paired
from .scores import COUNTS, SUITES

Z95 = 1.959963984540054
ZUP = 1.6448536269514722


def upper(k, n):
    if type(k) is not int or type(n) is not int or not n > 0 or not 0 <= k <= n:
        raise ValueError("invalid discordance count")
    p = k / n
    z2 = ZUP**2
    return min(
        1.0,
        (p + z2/(2*n) + ZUP*sqrt(p*(1-p)/n + z2/(4*n*n)))
        / (1 + z2/n),
    )


def count(p, h):
    if not 0 <= p <= 1 or not 0 < h < 1:
        raise ValueError("invalid probability or half-width")
    return max(1, ceil(Z95**2*p/h**2))


def plan(vectors):
    for quant in QUANTS:
        for sid, n in enumerate(COUNTS):
            rows = [
                paired(vectors[m, quant, sid])
                for m in range(len(MODELS))
            ]

            def envelope(group):
                k = max(rows[m].lost + rows[m].gained for m in group)
                if not all(rows[m].n == n for m in group):
                    raise ValueError("unexpected suite size")
                p, u = k/n, upper(k, n)
                return (
                    k, p, u, Z95*sqrt(u/n),
                    count(p, .05), count(p, .02),
                    count(u, .05), count(u, .02),
                )

            yield quant, SUITES[sid], n, envelope(INDEPENDENT), envelope((0,))


def tables(vectors):
    rows = list(plan(vectors))
    out = [
        "| Format | Suite | Pilot n | Held-out max discordance / n | Upper % | Nominal pilot h (pp) | Observed n 5/2pp | Upper n 5/2pp | Qwen discordance / n | Upper % | Nominal pilot h (pp) | Observed n 5/2pp | Upper n 5/2pp |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for q, s, n, a, b in rows:
        def cell(x):
            k, p, u, h, o5, o2, u5, u2 = x
            return (
                f"{k}/{n} ({100*p:.1f}%) | {100*u:.1f} | {100*h:.1f} | "
                f"{o5}/{o2} | {u5}/{u2}"
            )

        out.append(f"| {q} | {s} | {n} | {cell(a)} | {cell(b)} |")
    out.extend([
        "",
        "| Format | Group | Observed n 5pp | Observed n 2pp | Upper n 5pp | Upper n 2pp |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for q in QUANTS:
        for label, gi in (("Held-out", 3), ("Qwen", 4)):
            vals = tuple(
                sum(r[gi][j] for r in rows if r[0] == q)
                for j in range(4, 8)
            )
            out.append(f"| {q} | {label} | " + " | ".join(map(str, vals)) + " |")
    out.extend([
        "",
        "| Suite | Existing n | Shared upper n 5pp | Shared upper n 2pp |",
        "|---|---:|---:|---:|",
    ])
    total5 = total2 = 0
    for s, n in zip(SUITES, COUNTS):
        a, b = (
            max(r[g][j] for r in rows if r[1] == s for g in (3, 4))
            for j in (6, 7)
        )
        total5 += a
        total2 += b
        out.append(f"| {s} | {n} | {a} | {b} |")
    out.append(f"| Total | {sum(COUNTS)} | {total5} | {total2} |")
    return "\n".join(out)


if __name__ == "__main__":
    print(tables(load(Path("scores"))))
