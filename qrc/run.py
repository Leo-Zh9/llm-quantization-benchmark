import hashlib
import json
import subprocess
import time
from datetime import date
from pathlib import Path

from huggingface_hub import hf_hub_download

from . import llama
from .client import chat, run_all
from .config import DATA, Model, exe, gpu, llama_build
from .suites import SUITES, load
from .data import wikitext

KLD_CHUNKS = 40
TASK_CTX = 32768
TASK_SLOTS = 4
VRAM_CTX = (8192, 32768)


def download(m: Model, quant: str):
    if m.local_only:
        m.path(quant)  # validates local manifest and file; never fall back to Hub
        return
    target = m.path(quant)
    if target.exists():
        return
    src = m.quants[quant]
    print(f"  downloading {src}", flush=True)
    hf_hub_download(m.repo, src, revision=m.revision or None, local_dir=m.dir)
    if target.name != src:
        # BF16 reference -> F16 copy: Turing GPUs (T4, RTX 20xx) have no BF16 math, and BF16 fits in
        # F16 exactly except for values below F16's normal range, which a model's weights don't use.
        print(f"  converting {src} -> {target.name}", flush=True)
        subprocess.run([exe("llama-quantize"), str(m.dir / src), str(target), "F16"], check=True,
                       capture_output=True)
        (m.dir / src).unlink()


def _record(path, base: dict):
    r = json.loads(path.read_text()) if path.exists() else {}
    if r and r.get("revision") != base.get("revision"):
        raise ValueError(f"model revision changed; remove stale results at {path.parent}")
    r.update(base)
    return r


def _save(path, r):
    r["updated"] = str(date.today())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(r, indent=1))


def run_tasks(m: Model, quant: str, out_dir, suites: list, limit: int | None = None, on_suite=None, *, full_offload=False, on_ready=None) -> dict:
    res = {}
    # Preserve the public benchmark's fitting settings. The controlled smoke
    # instead requires explicit full layer placement and observable load logs.
    extra = m.server_args + ["-lv", "4"] if full_offload else m.server_args
    kwargs = {"full_offload": True} if full_offload else {}
    log_path = out_dir / "logs" / f"{quant}-server.log"
    with llama.server(m.path(quant), log_path, ctx=TASK_CTX,
                      parallel=TASK_SLOTS, extra=extra, **kwargs):
        if on_ready is not None:
            on_ready(log_path)
        for name in suites:
            make, score = SUITES[name]
            items = load(name)[:limit]
            t0 = time.time()

            def one(it):
                req = make(it)
                error = None
                try:
                    resp = chat(req["messages"], req["max_tokens"], req.get("tools"), m.chat_template_kwargs)
                    ok = bool(score(it, resp))
                except Exception as e:
                    error = f"{type(e).__name__}: {e}"
                    resp, ok = {"content": f"ERROR: {error}", "tool_calls": []}, False
                item_id = it.get("id") or it.get("task_id") or it.get("key")
                return {"id": str(item_id), "ok": ok, "content": resp["content"],
                        "content_chars": len(resp["content"]),
                        "tool_calls": resp.get("tool_calls"), "prompt_tokens": resp.get("prompt_tokens"),
                        "completion_tokens": resp.get("completion_tokens"), "finish": resp.get("finish_reason"),
                        **({"error": error} if error else {})}

            # Two 16k prompts can exceed the shared 32k KV pool after tokenization.
            workers = 1 if name == "longctx" else TASK_SLOTS
            rows = run_all(one, items, workers)
            (out_dir / "items" / quant).mkdir(parents=True, exist_ok=True)
            with open(out_dir / "items" / quant / f"{name}.jsonl", "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            errors = [r for r in rows if r.get("error")]
            if errors:
                first = errors[0]
                raise RuntimeError(f"{m.slug}/{quant}/{name}: {len(errors)} request/scorer errors; "
                                   f"first {first['id']}: {first['error']}")
            n_ok = sum(r["ok"] for r in rows)
            secs = time.time() - t0
            res[name] = {"score": round(100 * n_ok / len(rows), 2), "n": len(rows), "seconds": round(secs)}
            if name == "longctx":
                res[name]["workers"] = workers
            if on_suite:
                on_suite(name, res[name])
            print(f"  {name:<10} {n_ok}/{len(rows)} = {res[name]['score']:.1f}%  ({secs:.0f}s)", flush=True)
    return res


def _suite_complete(path, suite, limit):
    if not path.is_file():
        return False
    try:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        expected = [str(it.get("id") or it.get("task_id") or it.get("key")) for it in load(suite)[:limit]]
        return [r["id"] for r in rows] == expected and all(
            type(r["ok"]) is bool and not r.get("error") and not r["content"].startswith("ERROR:")
            for r in rows)
    except (ValueError, KeyError, TypeError):
        return False


def _order(m: Model, quants):
    order = [m.reference] + [q for q in m.quants if q != m.reference]
    return [q for q in order if not quants or q in quants]


def input_fingerprints():
    files = {s: DATA / f"{s}.jsonl" for s in SUITES}
    files["wikitext"] = wikitext()
    return {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in files.items()}



def quality(m: Model, quants=None, suites=None, force=False, cleanup=False, limit=None, chunks=KLD_CHUNKS):
    """KL divergence vs the reference and the task suites. GPU-independent up to kernel noise."""
    if m.local_only:
        raise ValueError("controlled recipes support compatibility smoke only")
    llama.require_gpu()
    g, build = gpu(), llama_build()
    out = m.quality_dir()
    suites = suites or list(SUITES)
    base_logits = m.dir / f"kld-base-{chunks}.bin"
    fingerprints = input_fingerprints()
    scoring = {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
               for name in ("suites.py", "ifeval.py", "client.py")}
    settings = {"context": TASK_CTX, "slots": TASK_SLOTS, "longctx_workers": 1,
                "server_args": m.server_args, "chat_template_kwargs": m.chat_template_kwargs}
    protocol = {"input_sha256": fingerprints, "scoring_sha256": scoring, "task_settings": settings}
    for q in _order(m, quants):
        path = out / f"{q}.json"
        r = _record(path, {"model": m.name, "quant": q, "file": m.quants[q], "reference": q == m.reference,
                           **({"revision": m.revision} if m.revision else {})})
        if ("tasks" in r or "kld" in r) and any(r.get(k) != v for k, v in protocol.items()):
            raise ValueError(f"{m.slug}/{q}: existing results have a different or unrecorded protocol; use a fresh results directory")
        env = {"gpu": g["name"], "llama_cpp": build}
        if ("tasks_env" in r and r["tasks_env"] != env) or (
                "kld_env" in r and r["kld_env"] != {**env, "chunks": chunks}):
            raise ValueError(f"{m.slug}/{q}: existing results have a different GPU/build or KL context; use a fresh results directory")
        r.update(protocol)
        print(f"[quality {m.name} {q}]", flush=True)
        download(m, q)
        r["size_gb"] = round(m.path(q).stat().st_size / 1e9, 2)
        if force or "kld" not in r:
            if q != m.reference and not base_logits.exists():
                raise RuntimeError(f"run the reference ({m.reference}) first: {base_logits} is missing")
            r["kld"] = llama.kld(m.path(q), base_logits, out / "logs" / q / "kld.log", chunks,
                                 make_base=q == m.reference)
            r["kld_env"] = {"gpu": g["name"], "llama_cpp": build, "chunks": chunks}
            print(f"  kld {r['kld']}", flush=True)
            _save(path, r)
        todo = [s for s in suites if force or s not in r.get("tasks", {})
                or (s == "longctx" and r.get("tasks", {}).get(s, {}).get("workers") != 1)
                or not _suite_complete(out / "items" / q / f"{s}.jsonl", s, limit)]
        if todo:
            def checkpoint(name, result):
                r.setdefault("tasks", {})[name] = result
                r["tasks_env"] = {"gpu": g["name"], "llama_cpp": build}
                _save(path, r)
            run_tasks(m, q, out, todo, limit, on_suite=checkpoint)
        if cleanup and q != m.reference:
            m.path(q).unlink(missing_ok=True)
    return out


def speed(m: Model, quants=None, force=False, cleanup=False):
    """VRAM at fixed contexts (llama.cpp's own buffer accounting) and llama-bench throughput."""
    if m.local_only:
        raise ValueError("controlled recipes support compatibility smoke only")
    llama.require_gpu()
    g, build = gpu(), llama_build()
    out = m.speed_dir(g["slug"])
    for q in _order(m, quants):
        path = out / f"{q}.json"
        r = _record(path, {"model": m.name, "quant": q, "gpu": g, "llama_cpp": build,
                           **({"revision": m.revision} if m.revision else {})})
        print(f"[speed {m.name} {q} on {g['name']}]", flush=True)
        download(m, q)
        if force or "vram" not in r:
            r["vram"] = {str(c): llama.measure_vram(m.path(q), out / "logs" / q, c, m.server_args) for c in VRAM_CTX}
            print(f"  vram {[r['vram'][str(c)].get('total_mib') for c in VRAM_CTX]} MiB", flush=True)
            _save(path, r)
        if force or "bench" not in r:
            r["bench"] = llama.bench(m.path(q))
            print(f"  bench {r['bench']}", flush=True)
            _save(path, r)
        if cleanup and q != m.reference:
            m.path(q).unlink(missing_ok=True)
    return out
