"""Kaggle wrapper for the preregistered five-suite runners.

Protocols: reports/noncoding-cohort-protocol.md and, for Nemotron,
reports/nemotron-3-nano-4b-noncoding-runner.md. This process stages the owner's
prerequisites in private scratch, proves two T4s, runs one allowlisted runner in
its own process group under the wall cap, deletes all scratch, and only then
publishes the verified scores-only archive. It can start no other benchmark.
Run it through five-suite-run.ipynb.
"""
import argparse
import hashlib
import json
import os
import secrets
import shutil
import signal
import stat
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

CHECKOUT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CHECKOUT))

from qrc import noncoding_runner as runtime, noncoding_scores as evidence  # noqa: E402


@dataclass(frozen=True)
class Cohort:
    name: str
    module: str
    outer_minutes: int
    inner_min: int
    inner_max: int
    tools: tuple


COHORTS = {
    "controlled": Cohort(evidence.CONTROLLED, "qrc.controlled_noncoding", 240, 120, 225,
                         ("llama-server", "llama-imatrix", "llama-quantize", "llama-bench")),
    "qwen17": Cohort(evidence.QWEN, "qrc.qwen17_noncoding", 180, 90, 165,
                     ("llama-server", "llama-quantize", "llama-perplexity", "llama-bench")),
    "nemotron": Cohort(evidence.NEMOTRON, "qrc.nemotron_noncoding", 240, 90, 225,
                       ("llama-server", "llama-quantize", "llama-bench")),
}
PROBE_MODULE = "qrc.gpu_probe"
PROBE_MODE = "nvml-cuda-v1"
RESERVE_SECONDS = 600  # kept back from the outer cap for cleanup and publication
SCRATCH = Path("/tmp")
OUTPUT = Path("/kaggle/working")
PREFIX = "qrc-five-suite-"
SYSTEM_PATH = "/usr/local/nvidia/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin"
SYSTEM_LIBS = "/usr/local/nvidia/lib64:/usr/local/cuda/lib64"


class Refused(ValueError):
    """A failed precondition. Messages are fixed text with no private data."""


class Interrupted(BaseException):
    pass


def require(condition, message):
    if not condition:
        raise Refused(message)


def stage(name):
    print(f"five-suite stage: {name}", flush=True)


def check_workspace(workspace, scratch, checkout):
    """Accept only a fresh private directory holding nothing but this checkout."""
    workspace = Path(workspace)
    require(workspace.parent == scratch and workspace.name.startswith(PREFIX),
            f"workspace must be a {PREFIX}* directory directly under scratch")
    try:
        runtime.private_directory(workspace, scratch)
    except (OSError, ValueError):
        raise Refused("workspace must be an owned mode-0700 directory without symlinks") from None
    require(checkout == workspace / "checkout" and not checkout.is_symlink()
            and runtime.config.ROOT == checkout
            and [p.name for p in workspace.iterdir()] == ["checkout"],
            "workspace must be fresh and hold only the running checkout")
    return workspace


def check_clock(cohort, started, quota_hours):
    require(evidence.number(quota_hours, cohort.outer_minutes / 60, 1000),
            "remaining GPU quota does not cover the whole wall cap")
    require(evidence.number(started, 0, time.monotonic())
            and time.monotonic() - started < cohort.outer_minutes * 60,
            "invalid or expired session start")
    return started + cohort.outer_minutes * 60


def check_output(output, destination):
    """Try the publisher's rename now. After the run, a failure would lose the scores."""
    require(output.is_dir() and not os.path.lexists(destination),
            "output directory is missing or already holds a result")
    name = ".output-check-" + secrets.token_hex(16)
    try:
        directory = evidence.open_directory(output)
        try:
            os.close(os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600,
                             dir_fd=directory))
            evidence.rename_fresh(directory, name, name + "-renamed")
            os.fsync(directory)
        finally:
            for left in (name, name + "-renamed"):
                if evidence.entry(directory, left) is not None:
                    os.unlink(left, dir_fd=directory)
            os.close(directory)
    except (AttributeError, OSError, ValueError):
        raise Refused("output directory cannot take an atomic rename") from None


def check_checkout(commit, tree):
    try:
        runtime.check_source(commit, tree)
    except (OSError, ValueError, subprocess.SubprocessError):
        raise Refused("checkout is dirty or differs from the pinned commit and tree") from None


def read_prerequisite(path, cohort):
    """Read the owner's compatibility file and check its pinned length and hash."""
    size, digest = evidence.COMPATIBILITY[cohort.name]
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        raise Refused("compatibility prerequisite is missing or unreadable") from None
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        require(stat.S_ISREG(info.st_mode) and info.st_size == size,
                "compatibility prerequisite has the wrong type or length")
        raw = stream.read(size + 1)
    require(len(raw) == size and hashlib.sha256(raw).hexdigest() == digest,
            "compatibility prerequisite hash differs")
    return raw


def stage_binaries(source, target, tools):
    """Copy a flat llama.cpp build into scratch. The runner checks its build."""
    source = Path(source)
    require(source.is_dir(), "llama.cpp directory is missing")
    root = source.resolve(strict=True)
    entries = sorted(root.iterdir())
    for entry in entries:
        # A library symlink may point to a sibling, never outside or to a folder.
        try:
            real = entry.resolve(strict=True)
        except (OSError, RuntimeError):
            raise Refused("llama.cpp directory has a broken link") from None
        require(real.parent == root and real.is_file(),
                "llama.cpp directory must be flat, with no outside links")
    require(set(tools) <= {p.name for p in entries}, "llama.cpp directory lacks a required tool")
    target.mkdir(mode=0o700)
    for entry in entries:
        if entry.is_symlink():
            (target / entry.name).symlink_to(entry.resolve().name)
        else:
            shutil.copyfile(entry, target / entry.name)
    for name in tools:
        (target / name).chmod(0o700)  # Kaggle inputs can lose the execute bit


def child_env(workspace):
    """Built from nothing, so no notebook credential reaches the runner."""
    llama_dir = str(workspace / "llama")
    return {"PATH": SYSTEM_PATH, "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8",
            "HOME": str(workspace / "home"), "TMPDIR": str(workspace / "tmp"),
            "HF_HOME": str(workspace / "hf"), "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
            "PYTHONDONTWRITEBYTECODE": "1", "CUDA_VISIBLE_DEVICES": "0",
            "LD_LIBRARY_PATH": f"{llama_dir}:{SYSTEM_LIBS}",
            "QRC_LLAMA_DIR": llama_dir, "QRC_MODELS_DIR": str(workspace / "models"),
            "QRC_GPU_PROBE": PROBE_MODE, "QRC_PREFLIGHT_ROOT": str(workspace / "probe")}


def probe_command():
    return [sys.executable, "-B", "-m", PROBE_MODULE]


def runner_command(cohort, workspace, compatibility, commit, tree, minutes):
    return [sys.executable, "-B", "-m", cohort.module, str(workspace),
            "--compatibility", str(compatibility), "--source-commit", commit,
            "--source-tree", tree, "--budget-minutes", str(minutes), "--fresh-five-suite"]


def require_allowed_command(argv):
    """Only the GPU probe or an exact five-suite runner command may start."""
    if argv == probe_command():
        return
    for cohort in COHORTS.values():
        if len(argv) == 14 and argv[3] == cohort.module:
            if argv == runner_command(cohort, argv[4], argv[6], argv[8], argv[10], argv[12]):
                return
    raise Refused("command is not an allowlisted five-suite command")


def supervise(argv, env, cwd, deadline, stdout=subprocess.DEVNULL):
    """Run in a new session and kill the whole group on every exit path."""
    require_allowed_command(argv)
    remaining = deadline - time.monotonic()
    require(remaining > 0, "wall cap reached")
    process = subprocess.Popen(argv, env=env, cwd=cwd, stdin=subprocess.DEVNULL, stdout=stdout,
                               stderr=subprocess.DEVNULL, start_new_session=True)
    try:
        return process.wait(timeout=remaining)
    except subprocess.TimeoutExpired:
        raise Refused("wall cap reached") from None
    finally:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        process.wait()


def probe_receipt(env, cwd, workspace, deadline):
    path = workspace / "probe-receipt.json"
    with path.open("xb") as output:
        code = supervise(probe_command(), env, cwd, min(deadline, time.monotonic() + 150), output)
    require(code == 0, "two-T4 hardware proof failed")
    try:
        return evidence.strict_json(evidence.strict_read(path, workspace, 8192))
    except (OSError, ValueError):
        raise Refused("two-T4 hardware proof is unreadable") from None


def check_two_t4(receipt):
    """Return the receipt digest the runner must reproduce at every GPU check."""
    try:
        rows = receipt["physical"]
        valid = (len(rows) == 2 and [r["physical_index"] for r in rows] == [0, 1]
                 and all(r["name"] == "Tesla T4" for r in rows)
                 and len({r["uuid"] for r in rows}) == 2 and receipt["selected"] == rows[0])
    except (KeyError, TypeError):
        valid = False
    require(valid, "exactly two Tesla T4 GPUs are required")
    canonical = json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(canonical).hexdigest()


def run(cohort_key, workspace, compatibility, llama_source, commit, tree, quota_hours, started,
        *, scratch=SCRATCH, output=OUTPUT, checkout=CHECKOUT):
    require(cohort_key in COHORTS, "unknown five-suite cohort")
    cohort = COHORTS[cohort_key]
    stage("workspace")
    workspace = check_workspace(workspace, scratch, checkout)
    # From here the workspace is ours, and every exit path deletes it.
    try:
        stage("preconditions")
        deadline = check_clock(cohort, started, quota_hours)
        destination = output / f"{cohort.name}-scores.zip"
        check_output(output, destination)
        check_checkout(commit, tree)
        raw_prior = read_prerequisite(compatibility, cohort)
        prior = workspace / "compatibility"
        runtime.write_private(prior, raw_prior)
        stage_binaries(llama_source, workspace / "llama", cohort.tools)
        for name in ("home", "tmp", "hf", "probe"):
            (workspace / name).mkdir(mode=0o700)
        env = child_env(workspace)
        stage("two-T4 proof")
        env["QRC_EXPECTED_GPU_RECEIPT_SHA256"] = check_two_t4(
            probe_receipt(env, checkout, workspace, deadline))
        child_deadline = deadline - RESERVE_SECONDS
        minutes = min(cohort.inner_max, int((child_deadline - time.monotonic()) // 60))
        require(minutes >= cohort.inner_min, "setup left too little of the wall cap")
        stage("runner")
        code = supervise(runner_command(cohort, workspace, prior, commit, tree, minutes),
                         env, checkout, child_deadline)
        require(code == 0, "runner failed; no output is eligible")
        stage("verify")
        raw = evidence.strict_read(workspace / "scores.zip", workspace, evidence.MAX_ZIP)
        evidence.verify_archive(raw, cohort.name, commit, tree)
    finally:
        signal.alarm(0)  # the cap must not interrupt cleanup
        stage("cleanup")
        shutil.rmtree(workspace)
    require(not os.path.lexists(workspace), "private workspace survived cleanup")
    require(time.monotonic() < deadline, "wall cap reached")
    stage("publish")
    return evidence.publish_checked(raw, destination, cohort.name, commit, tree)


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("cohort", choices=tuple(COHORTS))
    parser.add_argument("workspace", type=Path)
    parser.add_argument("--compatibility", required=True, type=Path)
    parser.add_argument("--llama-dir", required=True, type=Path)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--source-tree", required=True)
    parser.add_argument("--quota-hours", required=True, type=float)
    parser.add_argument("--started-monotonic", required=True, type=float)
    return parser.parse_args(argv)


def interrupt(*_):
    raise Interrupted


def main(argv=None):
    args = parse(argv)
    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGALRM, interrupt)
    # One outer alarm also covers setup steps that have no timeout of their own.
    end = args.started_monotonic + COHORTS[args.cohort].outer_minutes * 60
    left = end - time.monotonic()
    if 0 < left <= 240 * 60:
        signal.alarm(max(1, int(left)))
    try:
        result = run(args.cohort, args.workspace, args.compatibility, args.llama_dir,
                     args.source_commit, args.source_tree, args.quota_hours, args.started_monotonic)
    except Refused as error:
        print(f"five-suite refused: {error}", flush=True)
        raise SystemExit(1) from None
    except BaseException:
        # Exception text can carry private paths or data.
        print("five-suite failed; no output is eligible", flush=True)
        raise SystemExit(1) from None
    finally:
        signal.alarm(0)
    print(f"five-suite scores published: bytes={result['bytes']} sha256={result['sha256']}",
          flush=True)


if __name__ == "__main__":
    main()
