"""Descriptive, fixed-scope analysis of the five public score-only checkpoints."""
import argparse
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path
import random
from statistics import mean

from . import scores

MODELS = tuple(m[0] for m in scores.MODELS)
QUANTS = ("Q8_0", "Q5_K_M", "Q4_K_M")
ALL = tuple(range(5))
FAMILIES = ((1, 3), (2,), (4,))  # independent Granite, LFM, MiniCPM
INDEPENDENT = (1, 2, 3, 4)
DRAWS, SEED = 2000, 1234
MANIFEST_SHA = "4ad6846f502ad2ac474ac10efc817d53947d8cf0c9f4c5c232ed1a7273bc327d"
CSV_SET_SHA = "b2713ae20e6055abc3c84f3de4ac355d6e02e7f8158db892b6b7cf85e543a887"


@dataclass(frozen=True)
class Paired:
    n: int
    ref: int
    lost: int
    gained: int

    @property
    def quant(self): return self.ref - self.lost + self.gained

    @property
    def loss(self): return 100*self.lost/self.ref if self.ref else None

    @property
    def gain(self): return 100*self.gained/(self.n-self.ref) if self.n != self.ref else None

    @property
    def discord(self): return 100*(self.lost+self.gained)/self.n

    @property
    def delta(self): return 100*(self.gained-self.lost)/self.n


def paired(values, indices=None):
    # Encoded per-item pair: 0=00, 1=01, 2=10, 3=11.
    counts = [0, 0, 0, 0]
    for x in values if indices is None else (values[i] for i in indices):
        counts[x] += 1
    return Paired(sum(counts), counts[2]+counts[3], counts[2], counts[1])


def pool(cells):
    cells = tuple(cells)
    return Paired(*(sum(getattr(x,k) for x in cells) for k in ("n","ref","lost","gained")))


def load(root):
    root = Path(root)
    scores.require(sha256((root/"manifest.json").read_bytes()).hexdigest() == MANIFEST_SHA, "fixed score manifest differs")
    checksum = sha256()
    for path in sorted(root.glob("*.csv")):
        checksum.update(path.name.encode()+b"\0"+sha256(path.read_bytes()).digest())
    scores.require(checksum.hexdigest() == CSV_SET_SHA, "fixed score outcome files differ")
    scores.require(scores.validate(root) == 14448, "fixed score cohort differs")
    meta = json.loads((root/"manifest.json").read_bytes())
    scores.require(tuple(m["slug"] for m in meta["models"]) == MODELS, "fixed checkpoint order differs")
    result = {}
    for m in meta["models"]:
        mid = m["model_id"]
        def read(vid):
            # Read only approved numeric derivative after exact validation.
            lines = scores.path_for(root, mid, vid).read_text(encoding="ascii").splitlines()[1:]
            out, offset = [], 0
            for n in scores.COUNTS:
                out.append(tuple(int(x[-1]) for x in lines[offset:offset+n]))
                offset += n
            return out
        ref = read(m["reference_id"])
        for q in QUANTS:
            current = read(m["variants"].index(q))
            for sid, (a, b) in enumerate(zip(ref, current)):
                result[mid,q,sid] = tuple(2*x+y for x,y in zip(a,b))
    return result


def eligible(cells, field, groups):
    return tuple(tuple(m for m in group if getattr(cells[m],field) is not None) for group in groups)


def grouped(cells, field, groups, fixed=False):
    selected = groups if fixed else eligible(cells,field,groups)
    means = []
    for group in selected:
        if not group:
            continue
        values = [getattr(cells[m],field) for m in group]
        if any(v is None for v in values):
            return None, len(means)
        means.append(mean(values))
    return (mean(means), len(means)) if means else (None,0)


def macro(cells):
    cells = tuple(cells)
    ref = mean(c.ref/c.n for c in cells)
    loss = mean(c.lost/c.n for c in cells)
    gain = mean(c.gained/c.n for c in cells)
    acc = mean(c.quant/c.n for c in cells)
    assert math.isclose(acc,ref-loss+gain,abs_tol=1e-12)
    total = pool(cells)
    return {"reference":100*ref,"accuracy":100*acc,"retention":100*acc/ref if ref else None,
            "loss_penalty":100*loss/ref if ref else None,"gain_credit":100*gain/ref if ref else None,
            "lost":total.lost,"gained":total.gained,"discordant":total.lost+total.gained}


def interval(values, draws):
    usable = len(values)
    if usable < .95*draws or not usable:
        return {"bounds":None,"usable":usable,"draws":draws}
    values = sorted(values)
    return {"bounds":[values[math.floor((usable-1)*.025)],values[math.ceil((usable-1)*.975)]],"usable":usable,"draws":draws}


def reversal(rows, models):
    scores_ = [(rows[m]["accuracy"], rows[m]["retention"]) for m in models]
    count = 0
    for (a,r),(b,s) in combinations(scores_,2):
        if r is not None and s is not None and abs(a-b)>1e-10 and abs(r-s)>1e-10 and (a-b)*(r-s)<0:
            count += 1
    return {"reversed":count,"total":len(scores_)*(len(scores_)-1)//2}


def analyze(vectors, draws=DRAWS, seed=SEED):
    expected = {(m,q,sid) for m in ALL for q in QUANTS for sid in range(len(scores.SUITES))}
    scores.require(set(vectors)==expected and all(len(values)==scores.COUNTS[sid] and all(type(x) is int and x in (0,1,2,3) for x in values)
                                          for (m,q,sid),values in vectors.items()), "invalid vectors")
    observed = {key:paired(values) for key,values in vectors.items()}
    suite_rows, fixed_eligible, suite_draws, macro_rows, macro_draws = {},{},{},{},{}
    for q in QUANTS:
        for sid in range(len(scores.SUITES)):
            cells = [observed[m,q,sid] for m in ALL]
            equal, n_models = grouped(cells,"loss",tuple((m,) for m in ALL))
            fam_loss, n_fam = grouped(cells,"loss",FAMILIES)
            fam_gain, n_gain = grouped(cells,"gain",FAMILIES)
            suite_rows[q,sid] = {"pooled_loss":pool(cells).loss,"checkpoint_loss":equal,
                              "eligible_checkpoints":n_models,"family_loss":fam_loss,"loss_families":n_fam,
                              "family_gain":fam_gain,"gain_families":n_gain,
                              "family_discord":grouped(cells,"discord",FAMILIES)[0],
                              "family_delta":grouped(cells,"delta",FAMILIES)[0]}
            fixed_eligible[q,sid] = eligible(cells,"loss",FAMILIES)
            suite_draws[q,sid] = []
        for m in ALL:
            macro_rows[m,q] = macro(observed[m,q,s] for s in range(len(scores.SUITES)))
            macro_draws[m,q] = []
    rng = random.Random(seed)
    for _ in range(draws):
        indices = [[rng.randrange(n) for _ in range(n)] for n in scores.COUNTS]
        sampled = {key:paired(values,indices[key[2]]) for key,values in vectors.items()}
        for q in QUANTS:
            for sid in range(len(scores.SUITES)):
                cells = [sampled[m,q,sid] for m in ALL]
                val,_ = grouped(cells,"loss",fixed_eligible[q,sid],fixed=True)
                if val is not None: suite_draws[q,sid].append(val)
            for m in ALL:
                val = macro(sampled[m,q,s] for s in range(len(scores.SUITES)))["retention"]
                if val is not None: macro_draws[m,q].append(val)
    for key,row in suite_rows.items():
        row["interval"] = interval(suite_draws[key],draws)
        q,sid = key
        row["checkpoint_losses"] = [observed[m,q,sid].loss for m in ALL]
    for key,row in macro_rows.items(): row["interval"] = interval(macro_draws[key],draws)
    reversals = {q:{"all":reversal({m:macro_rows[m,q] for m in ALL},ALL),
                   "independent":reversal({m:macro_rows[m,q] for m in ALL},INDEPENDENT)} for q in QUANTS}
    return suite_rows,macro_rows,reversals


def fmt(value): return "—" if value is None else f"{value:.2f}"


def ci(row):
    x = row["interval"]
    return ("—" if x["bounds"] is None else f"[{fmt(x['bounds'][0])}, {fmt(x['bounds'][1])}]") + (f" ({x['usable']}/{x['draws']})" if x["usable"] != x["draws"] else "")


def render(result):
    suite_rows,macro_rows,reversals=result
    lines=["| Format | Suite | Pooled loss % | Equal checkpoint loss % | Independent family loss % (95% interval) | Family gain % (eligible families) | Family discordance % | Family delta pp |",
           "|---|---|---:|---:|---:|---:|---:|---:|"]
    for q in QUANTS:
        for sid,suite in enumerate(scores.SUITES):
            r=suite_rows[q,sid]
            lines.append(f"| {q} | {suite} | {fmt(r['pooled_loss'])} | {fmt(r['checkpoint_loss'])} | {fmt(r['family_loss'])} {ci(r)} | {fmt(r['family_gain'])} ({r['gain_families']}) | {fmt(r['family_discord'])} | {fmt(r['family_delta'])} |")
    lines.extend(["", "### Within-checkpoint conditional losses (%)", "", "| Checkpoint | Format | " + " | ".join(scores.SUITES) + " |", "|---|---|" + "---:|"*len(scores.SUITES)])
    for m in ALL:
        for q in QUANTS:
            values = [fmt(suite_rows[q,sid]["checkpoint_losses"][m]) for sid in range(len(scores.SUITES))]
            lines.append(f"| {MODELS[m]} | {q} | " + " | ".join(values) + " |")
    for label,models in (("Same-family Qwen extension",(0,)),("Independent-family checkpoints",INDEPENDENT)):
        lines.extend(["",f"### {label}","","| Checkpoint | Format | Ref macro % | Quant macro % | Retention % (95% interval) | Loss penalty pp | Gain credit pp | Lost / gained / discordant |",
                      "|---|---|---:|---:|---:|---:|---:|---:|"])
        for m in models:
            for q in QUANTS:
                r=macro_rows[m,q]
                lines.append(f"| {MODELS[m]} | {q} | {fmt(r['reference'])} | {fmt(r['accuracy'])} | {fmt(r['retention'])} {ci(r)} | {fmt(r['loss_penalty'])} | {fmt(r['gain_credit'])} | {r['lost']} / {r['gained']} / {r['discordant']} |")
    lines.extend(["","| Format | Reversed model pairs (all) | Reversed pairs (independent only) |","|---|---:|---:|"])
    for q in QUANTS:
        a,b=reversals[q]["all"],reversals[q]["independent"]
        lines.append(f"| {q} | {a['reversed']}/{a['total']} | {b['reversed']}/{b['total']} |")
    return "\n".join(lines)+"\n"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=scores.ROOT/"scores")
    args=parser.parse_args()
    print(render(analyze(load(args.root))),end="")


if __name__=="__main__":
    main()
