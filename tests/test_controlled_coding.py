"""No generated code is executed in these unit tests; kernel probe uses trusted fixtures."""
import subprocess
import sys
from pathlib import Path

import pytest
from qrc import controlled_coding as isolation
from qrc import suites


def test_frozen_scorer_program_and_exit_semantics():
    observed = []
    item = {"prompt": "def square(x):\n", "entry_point": "square",
            "test": "def check(candidate): assert candidate(3) == 9"}
    response = {"content": "def square(x):\n    return x*x"}
    actual_run = subprocess.run
    def fake(args, *, cwd, capture_output, timeout):
        observed.append((Path(args[2]).read_text(), args[:2], capture_output, timeout))
        return subprocess.CompletedProcess(args, 0)
    wrapped = isolation.constrained_score(suites.coding_score, fake)
    assert wrapped.__code__ is suites.coding_score.__code__
    assert wrapped(item, response) is True
    assert observed == [("\ndef square(x):\n    return x*x\n\ndef check(candidate): assert candidate(3) == 9\n\ncheck(square)\n",
                         [sys.executable, "-I"], True, 20)]
    assert subprocess.run is actual_run
    def wrong(*args, **kwargs):
        return subprocess.CompletedProcess(args, 1)
    assert isolation.constrained_score(suites.coding_score, wrong)(item, response) is False
    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(args, 20)
    assert isolation.constrained_score(suites.coding_score, timeout)(item, response) is False
    def fail(*args, **kwargs):
        raise isolation.IsolationError("kernel unavailable")
    with pytest.raises(isolation.IsolationError):
        isolation.constrained_score(suites.coding_score, fail)(item, response)


def test_minimal_child_env():
    env = isolation.clean_env("/isolated")
    assert env == {"HOME": "/isolated", "TMPDIR": "/isolated", "LANG": "C.UTF-8",
                   "LC_ALL": "C.UTF-8", "PATH": "/nonexistent"}


def test_real_trusted_kernel_probe_or_fail_closed():
    # A disabled kernel is legitimate; absence of proof must be an
    # infrastructure exception, not a wrong model answer or unsafe fallback.
    try:
        isolation.check_program("import math; assert math.isqrt(16) == 4")
    except isolation.IsolationError as exc:
        assert "isolation" in str(exc)
