"""Task dispatch and private workspace checks for the five-suite protocol."""
import os
import socket
import subprocess
import time
from pathlib import Path

from . import config, data, llama, noncoding_scores as evidence, suites
from .client import chat, run_all

require = evidence.require
TASK_CTX, TASK_SLOTS = 32768, 4
VRAM_CTX, KL_CHUNKS = (8192, 32768), 40


def deadline_check(deadline):
    if time.monotonic() >= deadline:
        raise TimeoutError("private benchmark deadline")


def private_directory(path, root=None):
    path = Path(path)
    fd = evidence.open_directory(path)
    try:
        info = os.fstat(fd)
        require(info.st_uid == os.getuid() and not (info.st_mode & 0o077),
                "private directory permissions")
    finally:
        os.close(fd)
    if root is not None:
        require(path != root and path.is_relative_to(root), "outside private workspace")
    return path


def check_workspace(workspace):
    workspace = private_directory(workspace, Path("/tmp"))
    for path in (config.ROOT, config.MODELS_DIR, config.LLAMA_DIR):
        require(path.is_absolute() and path.resolve(strict=False) == path
                and path.is_relative_to(workspace), "checkout, models or binaries outside scratch")
    for name in ("HOME", "TMPDIR", "HF_HOME"):
        path = Path(os.environ[name])
        require(path.is_absolute() and path.resolve(strict=False) == path
                and (path == workspace or path.is_relative_to(workspace)), "cache outside scratch")
    require(config.CACHE == data.CACHE and llama.WIKI == config.CACHE / "wikitext-2-raw" / "wiki.test.raw"
            and config.CACHE.is_relative_to(config.ROOT)
            and os.environ.get("HF_HUB_DISABLE_IMPLICIT_TOKEN") == "1"
            and not llama.CPU, "unsafe runtime configuration")
    return workspace


def check_source(commit, tree):
    require(evidence.digest(commit, 40) and evidence.digest(tree, 40), "invalid checkout pins")
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=config.ROOT, timeout=30, text=True).strip()
    require(git("rev-parse", "HEAD") == commit and git("rev-parse", "HEAD^{tree}") == tree
            and git("status", "--porcelain", "--untracked-files=normal") == "", "checkout source differs")


def check_inputs():
    items = evidence.frozen_items()
    wiki = data.wikitext()
    require(wiki == llama.WIKI and evidence.sha(evidence.strict_read(wiki, config.ROOT, 32*1024**2))
            == evidence.INPUTS["wikitext"], "Wikitext fingerprint differs")
    return items


def write_private(path, raw):
    require(type(raw) is bytes and 0 < len(raw) <= evidence.MAX_RAW, "private output bound")
    # The caller owns the newly created mode-0700 workspace and no generated
    # code is ever executed. Exclusive files prevent accidental resume/reuse.
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600), "wb") as f:
        f.write(raw)


def task_paths(directory, model_path, extra, template, items, attest, deadline, *, full_offload=False):
    """Exact five fixed suites; never select from the six-suite registry."""
    require(tuple(map(len, items)) == evidence.COUNTS and extra == ["--reasoning", "off"]
            and template == {"enable_thinking": False}, "task settings differ")
    requests = (suites.math_request, suites.reasoning_request, suites.longctx_request,
                suites.tools_request, suites.instruct_request)
    scorers = (suites.math_score, suites.reasoning_score, suites.longctx_score,
               suites.tools_score, suites.instruct_score)
    directory.mkdir(mode=0o700, exist_ok=False)
    log = directory / "server.log"
    deadline_check(deadline)
    paths = []
    native = correct = None
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(("127.0.0.1", llama.PORT))
    with llama.server(model_path, log, ctx=TASK_CTX, parallel=TASK_SLOTS,
                      extra=extra + ["-lv", "4"], full_offload=full_offload):
        layers = attest(log)
        for index, (suite, fixtures, make, score) in enumerate(zip(evidence.SUITES, items, requests, scorers)):
            deadline_check(deadline)

            def one(item):
                deadline_check(deadline)
                req = make(item)
                resp = chat(req["messages"], req["max_tokens"], req.get("tools"), template)
                ok = score(item, resp)
                require(type(ok) is bool and type(resp["content"]) is str
                        and not resp["content"].startswith("ERROR:"), "invalid outcome")
                row = {"id": evidence.item_id(item), "ok": ok, "content": resp["content"],
                       "content_chars": len(resp["content"]), "tool_calls": resp["tool_calls"],
                       "prompt_tokens": resp.get("prompt_tokens"),
                       "completion_tokens": resp.get("completion_tokens"), "finish": resp.get("finish_reason")}
                evidence.normalized_row(row)
                return row

            # Same frozen client and pool.map ordering as the serial cohort.
            rows = run_all(one, fixtures, 1 if suite == "longctx" else TASK_SLOTS)
            deadline_check(deadline)
            require([r["id"] for r in rows] == [evidence.item_id(i) for i in fixtures],
                    "request count/order differs")
            target = directory / f"{index + 1}.jsonl"
            write_private(target, b"".join(evidence.canonical(r) for r in rows))
            paths.append(target)
            if suite == "tools":
                native, correct = evidence.native_json(rows), sum(r["ok"] for r in rows)
    require(len(paths) == 5 and native is not None and correct is not None, "incomplete task run")
    return paths, layers, native, correct
