"""Within-checkpoint workload-priority choices using public score-only evidence."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import random

from . import scores, score_retention

WEIGHTS = ((1,1,1,1,1,1), (3,3,3,1,1,1), (1,1,1,3,3,3))
CONTEXTS = (8192,32768)
BUDGETS = (2,4)  # binary GiB; fixed headroom is separate
HEADROOM = 512
TOLERANCE_PP = 1
DRAWS, SEED = 2000, 1234
EPSILON = 1e-10


@dataclass(frozen=True)
class Variant:
    model: int
    idx: int
    name: str
    suites: tuple
    memory_8k: float
    memory_32k: float
    decode: float
    decode_sd: float
    prefill: float
    prefill_sd: float

    def memory(self, context):
        scores.require(context in CONTEXTS,"unexpected context")
        return self.memory_8k if context==8192 else self.memory_32k


def load(root):
    root = Path(root)
    # This checks the exact manifest and all 28 CSV byte hashes, and validates
    # the score-only aggregate/schema. No raw response data is read.
    score_retention.load(root)
    meta = json.loads((root/"manifest.json").read_bytes())
    result = {}
    for row in meta["summary"]:
        mid,vid = row["model_id"],row["variant_id"]
        lines = scores.path_for(root,mid,vid).read_text(encoding="ascii").splitlines()[1:]
        suites,offset = [],0
        for n in scores.COUNTS:
            suites.append(tuple(int(x[-1]) for x in lines[offset:offset+n]));offset+=n
        m = row["metrics"]
        values = tuple(m[k] for k in ("vram_8192_mib","vram_32768_mib","tg128","tg128_sd","pp512","pp512_sd"))
        scores.require(all(scores.finite(v) for v in values) and min(values[0],values[1],values[2],values[4])>0
                       and min(values[3],values[5])>=0,"invalid recorded resource metric")
        result[mid,vid] = Variant(mid,vid,meta["models"][mid]["variants"][vid],tuple(suites),*values)
    scores.require(len(result)==28 and tuple(sum(m==i for m,_ in result) for i in range(5))==(12,4,4,4,4),
                   "fixed candidate set differs")
    return result


def suite_rates(variant,indices=None):
    return tuple(sum(values)/len(values) if indices is None else sum(values[i] for i in indices[sid])/len(indices[sid])
                 for sid,values in enumerate(variant.suites))


def weighted(rates,weights):
    return 100*sum(x*w for x,w in zip(rates,weights))/sum(weights)


def eligible(variants,context,budget):
    return tuple(v for v in variants if v.memory(context)+HEADROOM<=budget*1024)


def choose(variants,accuracy,context):
    if not variants:
        return None
    best=max(accuracy[v.idx] for v in variants)
    near=[v for v in variants if best-accuracy[v.idx]<=TOLERANCE_PP+EPSILON]
    v=min(near,key=lambda x:(-x.decode,x.memory(context),x.idx))
    return {"idx":v.idx,"accuracy":accuracy[v.idx],"gap":max(0.,best-accuracy[v.idx]),"best":best}


def analyze(variants,draws=DRAWS,seed=SEED):
    models={m:tuple(v for (mid,_),v in variants.items() if mid==m) for m in range(5)}
    cases={(m,c,b):eligible(models[m],c,b) for m in models for c in CONTEXTS for b in BUDGETS}
    rates={key:suite_rates(v) for key,v in variants.items()}
    def accuracies(model,values):
        return tuple({v.idx:weighted(values[model,v.idx],weight) for v in models[model]} for weight in WEIGHTS)
    point={m:accuracies(m,rates) for m in models}
    rows={}
    for (m,c,b),candidates in cases.items():
        picks=[choose(candidates,a,c) for a in point[m]]
        row={"eligible":len(candidates),"picks":picks,"differ_draws":[0,0],"draws":draws if candidates else 0}
        if candidates:
            for j in (1,2):
                picks[j]["balanced_regret"] = max(0.,picks[j]["best"]-point[m][j][picks[0]["idx"]])
        rows[m,c,b]=row
    rng=random.Random(seed)
    for _ in range(draws):
        indices=[[rng.randrange(n) for _ in range(n)] for n in scores.COUNTS]
        sampled={key:suite_rates(v,indices) for key,v in variants.items()}
        values={m:accuracies(m,sampled) for m in models}
        for (m,c,b),candidates in cases.items():
            if not candidates:
                continue
            picks=[choose(candidates,a,c)["idx"] for a in values[m]]
            for j in (1,2):
                rows[m,c,b]["differ_draws"][j-1]+=int(picks[j]!=picks[0])
    return rows


def fmt(x): return f"{x:.2f}"


def render(rows,variants):
    lines=["| Checkpoint | Context | Budget | Eligible | Balanced (accuracy%; gap pp) | Code/numeric (accuracy%; gap pp; balanced regret pp; changed draws%) | Tool/document (same metrics) |",
           "|---|---:|---:|---:|---|---|---|"]
    used=set()
    for (m,c,b),row in rows.items():
        cells=[]
        for j,pick in enumerate(row["picks"]):
            if pick is None:
                cells.append("No fit")
                continue
            v=variants[m,pick["idx"]];used.add((m,v.idx))
            text=f"{v.name} ({fmt(pick['accuracy'])}; {fmt(pick['gap'])}"
            if j:
                text+=f"; {fmt(pick['balanced_regret'])}; {fmt(100*row['differ_draws'][j-1]/row['draws'])}"
            cells.append(text+")")
        lines.append(f"| {score_retention.MODELS[m]} | {c//1024}k | {b} GiB | {row['eligible']} | " + " | ".join(cells) + " |")
    lines.extend(["","| Selected checkpoint | Variant | 8k buffers MiB | 32k buffers MiB | Decode tok/s (SD) | Prefill tok/s (SD) |",
                  "|---|---|---:|---:|---:|---:|"])
    for key in sorted(used):
        v=variants[key]
        lines.append(f"| {score_retention.MODELS[v.model]} | {v.name} | {v.memory_8k:.1f} | {v.memory_32k:.1f} | {v.decode:.1f} ({v.decode_sd:.1f}) | {v.prefill:.1f} ({v.prefill_sd:.1f}) |")
    return "\n".join(lines)+"\n"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=scores.ROOT/"scores")
    args=p.parse_args()
    variants=load(args.root)
    print(render(analyze(variants),variants),end="")


if __name__=="__main__":
    main()
