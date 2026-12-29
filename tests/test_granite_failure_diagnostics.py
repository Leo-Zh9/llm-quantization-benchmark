"""Failure receipts are fixed, private enums; never grading or task output."""
import os
import tempfile
from pathlib import Path
from unittest.mock import patch
import pytest

from qrc import granite_controlled_smoke as worker

def test_failure_stage_is_exclusive_and_fixed():
    with tempfile.TemporaryDirectory(prefix="granite-compat-",dir="/tmp") as d:
        root=Path(d)
        worker.mark("MATRIX_COVERAGE")
        worker.write_failure(root)
        path=root/worker.FAILURE_FILE
        assert path.read_bytes()==b"MATRIX_COVERAGE\n"
        assert path.stat().st_mode & 0o777 == 0o600
        worker.mark("SOURCE_HASH")
        with pytest.raises(FileExistsError):
            worker.write_failure(root)
        assert path.read_bytes()==b"MATRIX_COVERAGE\n"

def test_no_arbitrary_stage_or_foreign_workspace():
    with pytest.raises(ValueError):
        worker.mark("private generated response")
    with tempfile.TemporaryDirectory(prefix="other-",dir="/tmp") as d:
        root=Path(d)
        worker.mark("SOURCE_HASH")
        worker.write_failure(root)
        assert not list(root.iterdir())

def test_main_failure_never_prints_exception(capsys):
    with tempfile.TemporaryDirectory(prefix="granite-compat-",dir="/tmp") as d:
        root=Path(d)
        def fail(*args):
            worker.mark("IMATRIX_EXECUTION")
            raise ValueError("private generated response or path")
        with patch("sys.argv",["worker",d,"--source-commit","a"*40,"--source-tree","b"*40,
                               "--budget-minutes","90","--generate-and-smoke"]), \
             patch.object(worker.os,"getsid",side_effect=lambda _:os.getpid()), \
             patch.object(worker,"execute",side_effect=fail):
            with pytest.raises(SystemExit) as failed:
                worker.main()
        assert failed.value.code==1
        assert capsys.readouterr().out==""
        assert (root/worker.FAILURE_FILE).read_bytes()==b"IMATRIX_EXECUTION\n"
