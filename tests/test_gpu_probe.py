"""Strict identity and process-boundary checks for the optional T4 probe."""
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from qrc import gpu_probe as p

U0 = "GPU-11111111-2222-3333-4444-555555555555"
U1 = "GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
N = [[0, "Tesla T4", U0, "00000000:01:00.0", 15360*1024**2, "580.1", 0, 1, 0],
     [1, "Tesla T4", U1, "00000000:02:00.0", 15360*1024**2, "580.1", 0, 2, 0]]
C = [[0, "Tesla T4", U1, "0000:02:00.0"], [1, "Tesla T4", U0, "0000:01:00.0"]]
M = [[0, "Tesla T4", U0, "0000:01:00.0"]]


class GPUProbeTest(unittest.TestCase):
    def test_query_uses_fixed_loader_and_full_uuid_only(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(p, "run_probe", side_effect=[
                ("OK", N), ("OK", C), ("OK", M)]) as run:
            got = p.query(Path(tmp), time.monotonic()+120, "0")
            self.assertEqual(got["selected"], got["physical"][0])
            self.assertEqual(got["selected"]["uuid"], U0)
            self.assertEqual(got["selected"]["vram_mib"], 15360)
            for args in run.call_args_list:
                self.assertEqual(args.args[1]["LD_LIBRARY_PATH"], p.SYSTEM_LIBS)
                self.assertNotIn("LD_PRELOAD", args.args[1])
            self.assertNotIn("CUDA_VISIBLE_DEVICES", run.call_args_list[1].args[1])
            self.assertEqual(run.call_args_list[2].args[1]["CUDA_VISIBLE_DEVICES"], U0)

    def test_swapped_pairs_rejected(self):
        swapped = [[0, "Tesla T4", U1, "0000:01:00.0"], [1, "Tesla T4", U0, "0000:02:00.0"]]
        with tempfile.TemporaryDirectory() as tmp, patch.object(p, "run_probe", side_effect=[("OK", N), ("OK", swapped)]):
            with self.assertRaisesRegex(p.ProbeError, "^CUDA_NVML_PAIR_MISMATCH$"):
                p.query(Path(tmp), time.monotonic()+120, "0")

    def test_masked_uuid_and_bus_must_correspond(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(p, "run_probe", side_effect=[
                ("OK", N), ("OK", C), ("OK", [[0, "Tesla T4", U0, "0000:02:00.0"]])]):
            with self.assertRaisesRegex(p.ProbeError, "^MASKED_PAIR_MISMATCH$"):
                p.query(Path(tmp), time.monotonic()+120, "0")

    def test_other_requested_gpu_rejected(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(p, "run_probe", return_value=("OK", N)):
            with self.assertRaisesRegex(p.ProbeError, "^MASK_NOT_SELECTED$"):
                p.query(Path(tmp), time.monotonic()+120, U1)

    def test_invalid_rows(self):
        for index, value in [(0, False), (1, "H100"), (2, "GPU-00000000-0000-0000-0000-000000000000"), (3, "0000:00:00.0"), (4, 1), (5, "driver"), (6, 1)]:
            rows = [N[0].copy(), N[1].copy()]
            rows[0][index] = value
            with self.subTest(index=index), self.assertRaises(ValueError):
                p.validate(rows, 2, nvml=True)
        with self.assertRaises(ValueError):
            p.validate([N[0], N[0]], 2, nvml=True)

    def test_probe_failure_not_retried(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(p, "run_probe", return_value=("LIBRARY_UNAVAILABLE", None)) as run:
            with self.assertRaisesRegex(p.ProbeError, "^NVML_LIBRARY_UNAVAILABLE$"):
                p.query(Path(tmp), time.monotonic()+120, "0")
            self.assertEqual(run.call_count, 1)

    def test_private_root_and_explicit_mode(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"QRC_PREFLIGHT_ROOT":tmp}, clear=True):
            self.assertFalse(p.enabled())
            self.assertEqual(p.private_root(), Path(tmp))
            with self.assertRaisesRegex(p.ProbeError, "^EXPLICIT_MODE_REQUIRED$"):
                p.receipt()
            os.chmod(tmp, 0o755)
            with self.assertRaisesRegex(p.ProbeError, "^PRIVATE_ROOT_INVALID$"):
                p.private_root()
            os.chmod(tmp, 0o700)
            alias = Path(tmp) / "alias"
            alias.symlink_to(tmp)
            os.environ["QRC_PREFLIGHT_ROOT"] = str(alias)
            with self.assertRaisesRegex(p.ProbeError, "^PRIVATE_ROOT_INVALID$"):
                p.private_root()

    def test_receipt_cleans_child_directory(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"QRC_PREFLIGHT_ROOT":tmp,
                "QRC_GPU_PROBE":p.MODE, "CUDA_VISIBLE_DEVICES":"0"}, clear=True), patch.object(p,"query",side_effect=p.ProbeError("QUERY_TIMEOUT")):
            with self.assertRaisesRegex(p.ProbeError, "^QUERY_TIMEOUT$"):
                p.receipt()
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_bounded_success_and_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            got = p.bounded([sys.executable,"-I","-S","-c","print('ok')"], {}, Path(tmp), time.monotonic()+3)
            self.assertEqual(got, ("OK", b"ok\n", b""))
            got = p.bounded([sys.executable,"-I","-S","-c","print('x'*5000)"], {}, Path(tmp), time.monotonic()+3)
            self.assertEqual(got, ("OUTPUT_BOUND", b"", b""))

    def test_bounded_timeout_reaps_child(self):
        with tempfile.TemporaryDirectory() as tmp:
            pidfile = Path(tmp)/"pid"
            code = "import os,time;open('pid','w').write(str(os.getpid()));time.sleep(10)"
            got = p.bounded([sys.executable, "-I", "-S", "-c", code], {}, Path(tmp), time.monotonic()+0.5)
            self.assertEqual(got, ("QUERY_TIMEOUT", b"", b""))
            self.assertTrue(pidfile.exists())
            with self.assertRaises(ProcessLookupError):
                os.kill(int(pidfile.read_text()), 0)

    def test_sigterm_reaps_private_fixed_child(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = """
from pathlib import Path
import sys,time
from qrc import gpu_probe as p
def query(workspace,deadline,requested):
    code = "import os,time;open('pid','w').write(str(os.getpid()));time.sleep(30)"
    p.bounded([sys.executable, '-I', '-S', '-c', code], {}, workspace, deadline)
p.query=query
try: p.receipt()
except p.ProbeError as e:
    assert str(e) == 'QUERY_INTERRUPTED'
"""
            env = {**os.environ, "QRC_PREFLIGHT_ROOT":tmp, "QRC_GPU_PROBE":p.MODE, "CUDA_VISIBLE_DEVICES":"0"}
            child = subprocess.Popen([sys.executable, "-c", script], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                deadline = time.monotonic()+5
                while time.monotonic()<deadline:
                    files = list(Path(tmp).glob("*/pid"))
                    if files and files[0].stat().st_size:
                        break
                    time.sleep(.02)
                self.assertTrue(files and files[0].stat().st_size)
                pid = int(files[0].read_text())
                child.send_signal(signal.SIGTERM)
                self.assertEqual(child.wait(timeout=5), 0)
                with self.assertRaises(ProcessLookupError):
                    os.kill(pid, 0)
                self.assertEqual(list(Path(tmp).iterdir()), [])
            finally:
                if child.poll() is None:
                    child.kill()
                    child.wait()

    def test_expected_receipt_pins_both_physical_devices(self):
        import json
        import hashlib
        result = {"physical":[{"uuid":U0},{"uuid":U1}], "selected":{"uuid":U0}}
        digest = hashlib.sha256(json.dumps(result, sort_keys=True, separators=(",", ":")).encode("ascii")).hexdigest()
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"QRC_PREFLIGHT_ROOT":tmp,
                "QRC_GPU_PROBE":p.MODE, "CUDA_VISIBLE_DEVICES":"0", "QRC_EXPECTED_GPU_RECEIPT_SHA256":digest}, clear=True), patch.object(p,"query",return_value=result) as query:
            self.assertEqual(p.receipt(), result)
            query.return_value = {"physical":[{"uuid":U0},{"uuid":U0}], "selected":{"uuid":U0}}
            with self.assertRaisesRegex(p.ProbeError, "^EXPECTED_RECEIPT_MISMATCH$"):
                p.receipt()
            os.environ["QRC_EXPECTED_GPU_RECEIPT_SHA256"] = "bad"
            with self.assertRaisesRegex(p.ProbeError, "^EXPECTED_RECEIPT_INVALID$"):
                p.receipt()
            self.assertEqual(query.call_count,2)

    def test_evaluation_selection_requires_expected_receipt(self):
        with patch.dict(os.environ, {"QRC_GPU_PROBE":p.MODE}, clear=True), patch.object(p,"receipt") as receipt:
            with self.assertRaisesRegex(p.ProbeError, "^EXPECTED_RECEIPT_REQUIRED$"):
                p.selected()
            with self.assertRaisesRegex(p.ProbeError, "^EXPECTED_RECEIPT_REQUIRED$"):
                p.actual_selected()
            receipt.assert_not_called()
