"""Synthetic wrapper checks: no GPU, network, model files or generated code."""
import ast
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from qrc import controlled_noncoding, data, gpu_probe, llama, nemotron_noncoding
from qrc import noncoding_runner as runtime, noncoding_scores as evidence, qwen17_noncoding
from test_noncoding_scores import SOURCE

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("five_suite_wrapper",
                                              REPO / "kaggle" / "five-suite-wrapper.py")
wrapper = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = wrapper
spec.loader.exec_module(wrapper)

PRIOR = b"synthetic compatibility evidence"
REAL_PROBE = wrapper.probe_receipt
RUNNERS = {"controlled": controlled_noncoding, "qwen17": qwen17_noncoding,
           "nemotron": nemotron_noncoding}


def receipt(count=2, name="Tesla T4"):
    rows = [{"physical_index": i, "uuid": f"GPU-{i}", "name": name} for i in range(count)]
    return {"physical": rows, "selected": rows[0] if rows else None}


@pytest.fixture(params=tuple(wrapper.COHORTS))
def job(request, tmp_path, monkeypatch):
    key, cohort = request.param, wrapper.COHORTS[request.param]
    tmp = tmp_path.resolve()
    scratch, output = tmp / "scratch", tmp / "working"
    workspace = scratch / (wrapper.PREFIX + "test")
    checkout = workspace / "checkout"
    checkout.mkdir(parents=True)
    workspace.chmod(0o700)
    output.mkdir()

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=checkout, text=True).strip()
    git("init", "-q")
    git("config", "user.name", "fixture")
    git("config", "user.email", "fixture@invalid")
    (checkout / "tracked").write_text("frozen")
    git("add", "tracked")
    git("commit", "-qm", "fixture")
    monkeypatch.setattr(runtime.config, "ROOT", checkout)
    commit, tree = git("rev-parse", "HEAD"), git("rev-parse", "HEAD^{tree}")

    llama_dir = tmp / "llama-input"
    llama_dir.mkdir()
    for tool in cohort.tools:
        (llama_dir / tool).write_text("synthetic")
    (llama_dir / "libx.so.0").write_text("lib")
    (llama_dir / "libx.so").symlink_to("libx.so.0")
    prior = tmp / "prior"
    prior.write_bytes(PRIOR)
    monkeypatch.setitem(evidence.COMPATIBILITY, cohort.name,
                        (len(PRIOR), hashlib.sha256(PRIOR).hexdigest()))
    monkeypatch.setattr(wrapper, "probe_receipt", lambda *_: receipt())
    raw = evidence.archive_bytes({"summary.json": b"synthetic"})  # never verified here
    monkeypatch.setattr(evidence, "verify_archive", lambda *_: None)
    # renameat2 is Linux-only; keep its no-overwrite behaviour.
    def rename(fd, staged, name):
        os.link(staged, name, src_dir_fd=fd, dst_dir_fd=fd)
        os.unlink(staged, dir_fd=fd)
    monkeypatch.setattr(evidence, "rename_fresh", rename)
    spawned = []

    def fake_supervise(argv, env, cwd, deadline, stdout=None):
        wrapper.require_allowed_command(argv)
        spawned.append((argv, env, cwd, deadline))
        runtime.write_private(workspace / "scores.zip", raw)
        return 0
    monkeypatch.setattr(wrapper, "supervise", fake_supervise)
    state = SimpleNamespace(key=key, cohort=cohort, workspace=workspace, checkout=checkout,
                            output=output, llama=llama_dir, prior=prior, raw=raw, spawned=spawned,
                            commit=commit, tree=tree, quota=30.0, started=time.monotonic(),
                            final=output / f"{cohort.name}-scores.zip", scratch=scratch)
    state.run = lambda: wrapper.run(
        state.key, state.workspace, state.prior, state.llama, state.commit, state.tree,
        state.quota, state.started, scratch=scratch, output=output, checkout=checkout)
    return state


def refused(job, match):
    with pytest.raises(wrapper.Refused, match=match):
        job.run()
    assert not job.spawned and not job.final.exists() and not job.workspace.exists()


def test_publishes_only_after_scratch_is_gone(job, monkeypatch):
    original = evidence.publish_checked
    def publish(*args):
        assert not job.workspace.exists()
        return original(*args)
    monkeypatch.setattr(evidence, "publish_checked", publish)
    monkeypatch.setenv("KAGGLE_USER_SECRETS_TOKEN", "secret")
    monkeypatch.setenv("HF_TOKEN", "secret")
    result = job.run()
    assert job.final.read_bytes() == job.raw and result["bytes"] == len(job.raw)
    assert list(job.output.iterdir()) == [job.final]
    (argv, env, cwd, deadline), = job.spawned
    assert argv[3] == job.cohort.module and argv[-1] == "--fresh-five-suite" and cwd == job.checkout
    assert argv[argv.index("--budget-minutes") + 1] == str(job.cohort.inner_max)
    assert deadline == job.started + job.cohort.outer_minutes * 60 - wrapper.RESERVE_SECONDS
    assert env["CUDA_VISIBLE_DEVICES"] == "0" and "secret" not in env.values()
    assert re.fullmatch("[0-9a-f]{64}", env["QRC_EXPECTED_GPU_RECEIPT_SHA256"])


def test_runner_accepts_environment_and_command(job, monkeypatch):
    w = job.workspace
    env = wrapper.child_env(w)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    for name in ("home", "tmp", "hf"):
        (w / name).mkdir()
    cache = job.checkout / "data" / "cache"
    for target, name, value in (
            (runtime.config, "MODELS_DIR", Path(env["QRC_MODELS_DIR"])),
            (runtime.config, "LLAMA_DIR", Path(env["QRC_LLAMA_DIR"])),
            (runtime.config, "CACHE", cache), (data, "CACHE", cache), (llama, "CPU", False),
            (llama, "WIKI", cache / "wikitext-2-raw" / "wiki.test.raw"),
            (runtime, "private_directory", lambda path, root=None: path)):
        monkeypatch.setattr(target, name, value)
    assert runtime.check_workspace(w) == w

    ladder, seen = RUNNERS[job.key], []
    command = wrapper.runner_command(job.cohort, w, w / "compatibility", *SOURCE,
                                     job.cohort.inner_min)
    monkeypatch.setattr(sys, "argv", [command[3], *command[4:]])
    monkeypatch.setattr(os, "getsid", lambda _: os.getpid())
    monkeypatch.setattr(ladder, "execute", lambda *args: seen.append(args))
    ladder.main()
    assert seen == [(w, w / "compatibility", *SOURCE, job.cohort.inner_min)]


@pytest.mark.parametrize("case", ["missing", "hash", "length", "symlink"])
def test_bad_prerequisite(job, case):
    if case == "missing":
        job.prior.unlink()
    elif case == "hash":
        job.prior.write_bytes(b"X" + PRIOR[1:])
    elif case == "length":
        job.prior.write_bytes(PRIOR + b"X")
    else:
        link = job.prior.with_name("link")
        link.symlink_to(job.prior)
        job.prior = link
    refused(job, "prerequisite")


@pytest.mark.parametrize("case", ["modified", "untracked", "commit", "tree"])
def test_dirty_or_unpinned_checkout(job, case):
    if case == "modified":
        (job.checkout / "tracked").write_text("changed")
    elif case == "untracked":
        (job.checkout / "extra").write_text("new")
    else:
        setattr(job, case, "f" * 40)
    refused(job, "checkout")


@pytest.mark.parametrize("bad", [receipt(0), receipt(1), receipt(3), receipt(2, "Tesla P100"), {}])
def test_wrong_gpu_count_or_model(job, monkeypatch, bad):
    monkeypatch.setattr(wrapper, "probe_receipt", lambda *_: bad)
    refused(job, "two Tesla T4")


@pytest.mark.parametrize("case", ["no-dir", "no-tool", "outside", "nested"])
def test_bad_binaries(job, tmp_path, case):
    if case == "no-dir":
        job.llama = tmp_path / "absent"
    elif case == "no-tool":
        (job.llama / "llama-server").unlink()
    elif case == "outside":
        (job.llama / "escape.so").symlink_to(job.prior)
    else:
        (job.llama / "lib").mkdir()
    refused(job, "llama.cpp")


def started_ago(job, monkeypatch, seconds):
    """Fix the clock: a fresh CI runner has not been up as long as these sessions."""
    monkeypatch.setattr(wrapper.time, "monotonic", lambda: 1_000_000.0)
    job.started = 1_000_000.0 - seconds


@pytest.mark.parametrize("case", ["quota", "expired", "output"])
def test_clock_quota_and_existing_output(job, monkeypatch, case):
    if case == "quota":
        job.quota = job.cohort.outer_minutes / 60 - 0.1
    elif case == "expired":
        started_ago(job, monkeypatch, job.cohort.outer_minutes * 60 + 1)
    else:
        job.final.write_text("existing")
    with pytest.raises(wrapper.Refused):
        job.run()
    assert not job.spawned and not job.workspace.exists()
    if case == "output":
        assert job.final.read_text() == "existing"


@pytest.mark.parametrize("error", [OSError, AttributeError])
def test_output_without_atomic_rename_is_refused_first(job, monkeypatch, error):
    def rename(*_):
        raise error
    monkeypatch.setattr(evidence, "rename_fresh", rename)
    monkeypatch.setattr(wrapper, "probe_receipt", lambda *_: pytest.fail("GPU probe started"))
    refused(job, "atomic rename")
    assert not list(job.output.iterdir())


def test_setup_overrun_leaves_too_little_time(job, monkeypatch):
    started_ago(job, monkeypatch, (job.cohort.outer_minutes - job.cohort.inner_min) * 60)
    refused(job, "too little")


@pytest.mark.parametrize("case", ["exit", "timeout", "no-archive", "invalid", "interrupt"])
def test_failed_run_publishes_nothing(job, monkeypatch, case):
    def supervise(*_):
        (job.workspace / "private-raw").write_text("response")
        if case == "timeout":
            raise wrapper.Refused("wall cap reached")
        if case == "interrupt":
            raise wrapper.Interrupted
        if case == "invalid":
            runtime.write_private(job.workspace / "scores.zip", b"not an archive")
            def reject(*_):
                raise ValueError("invalid")
            monkeypatch.setattr(evidence, "verify_archive", reject)
        return 1 if case == "exit" else 0
    monkeypatch.setattr(wrapper, "supervise", supervise)
    with pytest.raises((ValueError, OSError, wrapper.Interrupted)):
        job.run()
    assert not job.workspace.exists() and not list(job.output.iterdir())


@pytest.mark.parametrize("case", ["name", "mode", "extra"])
def test_unsuitable_workspace_is_refused_and_not_deleted(job, case):
    if case == "name":
        job.workspace = job.scratch / "someone-elses-work"
    elif case == "mode":
        job.workspace.chmod(0o755)
    else:
        (job.workspace / "keep").write_text("keep")
    with pytest.raises(wrapper.Refused, match="workspace"):
        job.run()
    assert job.checkout.exists() and not job.spawned


@pytest.mark.parametrize("cohort", ["all", "coding", "full", "qrc.run", "controlled_full"])
def test_no_other_cohort(job, cohort):
    job.key = cohort
    with pytest.raises(wrapper.Refused, match="five-suite"):
        job.run()
    with pytest.raises(SystemExit):
        wrapper.parse([cohort, "w", "--compatibility", "c", "--llama-dir", "l",
                       "--source-commit", "a", "--source-tree", "b", "--quota-hours", "9",
                       "--started-monotonic", "1"])
    assert not job.spawned


def test_no_coding_command_can_start(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("process started")
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    valid = wrapper.runner_command(wrapper.COHORTS["qwen17"], "/w", "/c", *SOURCE, 90)
    wrapper.require_allowed_command(valid)
    bad = [[sys.executable, "-m", "qrc", "all", "model"],
           [*valid, "--suites", "coding"],
           valid[:-1],
           *([*valid[:3], module, *valid[4:]] for module in (
               "qrc", "qrc.run", "qrc.controlled_full", "qrc.controlled_coding",
               "qrc.qwen17_private"))]
    for argv in bad:
        with pytest.raises(wrapper.Refused, match="allowlisted"):
            wrapper.supervise(argv, {}, REPO, time.monotonic() + 10)


def test_sources_name_no_coding_entry_point():
    source = (REPO / "kaggle" / "five-suite-wrapper.py").read_text()
    notebook = json.loads((REPO / "kaggle" / "five-suite-run.ipynb").read_text())
    code = "\n".join("".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code")
    compile(code, "notebook", "exec")
    for text in (source, code):
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert node.value not in ("all", "qrc", "qrc.run")
        assert not re.search(r"qrc all|controlled_full|controlled_coding|qwen17_private", text)


def test_caps_and_pins_match_protocol():
    protocol = (REPO / "reports" / "noncoding-cohort-protocol.md").read_text()
    assert "controlled outer 240/internal at most 225; Qwen3 outer 180/internal at most 165" in protocol
    nemotron = (REPO / "reports" / "nemotron-3-nano-4b-noncoding-runner.md").read_text()
    assert "outer wall limit 240 minutes, inner run at most 225 minutes" in nemotron
    assert {k: (c.outer_minutes, c.inner_max) for k, c in wrapper.COHORTS.items()} == {
        "controlled": (240, 225), "qwen17": (180, 165), "nemotron": (240, 225)}
    for key, cohort in wrapper.COHORTS.items():
        size, digest = evidence.COMPATIBILITY[cohort.name]
        text = nemotron.replace("3,085-byte", "3085 bytes") if key == "nemotron" else protocol
        assert digest in text and f"{size} bytes" in text


@pytest.mark.parametrize("timeout", [False, True])
def test_supervise_kills_whole_group(tmp_path, monkeypatch, timeout):
    monkeypatch.setattr(wrapper, "require_allowed_command", lambda argv: None)
    pidfile = tmp_path / "pid"
    script = ("import os,subprocess,sys,time;"
              "assert os.getsid(0)==os.getpid();"
              "p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)']);"
              f"open({str(pidfile)!r},'w').write(str(p.pid));"
              + ("time.sleep(60)" if timeout else "sys.exit(0)"))
    argv = [sys.executable, "-c", script]
    if timeout:
        with pytest.raises(wrapper.Refused, match="wall cap"):
            wrapper.supervise(argv, dict(os.environ), tmp_path, time.monotonic() + 3)
    else:
        assert wrapper.supervise(argv, dict(os.environ), tmp_path, time.monotonic() + 30) == 0
    pid = int(pidfile.read_text())
    for _ in range(100):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.05)
    pytest.fail("grandchild survived")


@pytest.mark.parametrize("code", [0, 1])
def test_probe_output_and_failure(tmp_path, monkeypatch, code):
    root = tmp_path.resolve()
    def supervise(argv, env, cwd, deadline, stdout):
        assert argv == wrapper.probe_command()
        stdout.write(json.dumps(receipt()).encode())
        return code
    monkeypatch.setattr(wrapper, "supervise", supervise)
    if code:
        with pytest.raises(wrapper.Refused, match="hardware proof"):
            REAL_PROBE({}, root, root, time.monotonic() + 10)
    else:
        assert REAL_PROBE({}, root, root, time.monotonic() + 10) == receipt()


def test_runner_gpu_probe_accepts_wrapper_digest(tmp_path, monkeypatch):
    root = tmp_path.resolve() / "probe"
    root.mkdir(mode=0o700)
    value = receipt()
    monkeypatch.setattr(gpu_probe, "query", lambda *_: value)
    for name, setting in wrapper.child_env(root.parent).items():
        if name.startswith(("QRC_", "CUDA_")):
            monkeypatch.setenv(name, setting)
    monkeypatch.setenv("QRC_EXPECTED_GPU_RECEIPT_SHA256", wrapper.check_two_t4(value))
    assert gpu_probe.selected() == value["selected"]
