"""Opt-in, fixed-loader GPU identity probe for the Kaggle two-T4 environment.

The driver APIs only enumerate devices; no workload is executed. The default
nvidia-smi path is unchanged. Identity receipts are private execution evidence.
"""
import errno
import hashlib
import json
import os
import re
import signal
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

MODE = "nvml-cuda-v1"
SYSTEM_DIRS = ("/usr/bin", "/bin", "/usr/local/nvidia/bin", "/usr/local/cuda/bin", "/usr/local/bin")
SYSTEM_LIBS = "/usr/local/nvidia/lib64:/usr/local/cuda/lib64"
BUDGET_SECONDS = 120
MAX_CAPTURE = 4096


class ProbeError(RuntimeError):
    pass


def enabled():
    mode = os.environ.get("QRC_GPU_PROBE")
    if mode is not None and mode != MODE:
        raise ProbeError("UNKNOWN_PROBE_MODE")
    return mode == MODE


def private_root():
    value = os.environ.get("QRC_PREFLIGHT_ROOT")
    if not value:
        raise ProbeError("PRIVATE_ROOT_REQUIRED")
    root = Path(value)
    try:
        info = root.lstat()
        valid = (root.is_absolute() and str(root) == value and root.resolve(strict=True) == root
                 and stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid()
                 and stat.S_IMODE(info.st_mode) == 0o700)
    except (OSError, RuntimeError):
        valid = False
    if not valid:
        raise ProbeError("PRIVATE_ROOT_INVALID")
    return root


def bounded(args, env, workspace, deadline):
    # The fixed child does not start other processes. Keep it in the caller's
    # process group so the outer supervisor can kill both even on parent loss.
    limit = min(deadline, time.monotonic() + 30)
    if time.monotonic() >= limit:
        return "QUERY_TIMEOUT", b"", b""
    with tempfile.TemporaryFile(dir=workspace) as output, tempfile.TemporaryFile(dir=workspace) as errors:
        mask = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM})
        try:
            try:
                p = subprocess.Popen(args, env=env, cwd=workspace, stdin=subprocess.DEVNULL,
                    stdout=output, stderr=errors, close_fds=True)
            except OSError as e:
                status = ("SPAWN_MISSING" if e.errno == errno.ENOENT else
                          "SPAWN_DENIED" if e.errno in (errno.EACCES, errno.EPERM) else "SPAWN_OTHER")
                return status, b"", b""
            status = "OK"
            try:
                signal.pthread_sigmask(signal.SIG_SETMASK, mask)
                while True:
                    remaining = limit - time.monotonic()
                    if remaining <= 0:
                        status = "QUERY_TIMEOUT"
                        break
                    wait = os.waitid(os.P_PID, p.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
                    if wait is not None and wait.si_pid == p.pid:
                        break
                    time.sleep(min(remaining, 0.05))
            except OSError:
                status = "WAIT_FAILED"
            finally:
                signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM})
                # WNOWAIT reserves the PID until the final kill and reap.
                try:
                    os.kill(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                finally:
                    code = p.wait()
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, mask)
        if status != "OK":
            return status, b"", b""
        output.seek(0)
        errors.seek(0)
        stdout, stderr = output.read(MAX_CAPTURE + 1), errors.read(MAX_CAPTURE + 1)
        if max(len(stdout), len(stderr)) > MAX_CAPTURE:
            return "OUTPUT_BOUND", b"", b""
        if code < 0:
            return "QUERY_SIGNAL", b"", b""
        if code or stderr:
            return "QUERY_EXIT", b"", b""
        return "OK", stdout, b""


PROBE = r'''
import ctypes as c, json, sys, resource
resource.setrlimit(resource.RLIMIT_FSIZE, (4096, 4096))
mode = sys.argv[1]
class Rejected(Exception): pass
def call(lib, fname, types, *args, fail="API_FAILED"):
    f = getattr(lib, fname)
    f.argtypes = types
    f.restype = c.c_int
    if f(*args) != 0: raise Rejected(fail)
def string(a): return a.value.decode("ascii", "strict")
def buf(n): return c.create_string_buffer(n)
P = c.POINTER
V = c.c_void_p
I = c.c_int
U = c.c_uint
class Memory(c.Structure):
    _fields_ = [("total", c.c_ulonglong), ("free", c.c_ulonglong), ("used", c.c_ulonglong)]
class Pci(c.Structure):
    _fields_ = [("legacy", c.c_char*16), ("domain", U), ("bus", U),
                ("device", U), ("device_id", U), ("subsystem_id", U), ("bus_id", c.c_char*32)]
class UUID(c.Structure):
    _fields_ = [("bytes", c.c_ubyte*16)]
try:
    try:
        lib = c.CDLL("libnvidia-ml.so.1" if mode == "nvml" else "libcuda.so.1")
    except OSError:
        raise Rejected("LIBRARY_UNAVAILABLE")
    rows = []
    if mode == "nvml":
        call(lib, "nvmlInit_v2", [], fail="INIT_FAILED")
        try:
            n = U()
            call(lib, "nvmlDeviceGetCount_v2", [P(U)], c.byref(n))
            if n.value != 2: raise Rejected("COUNT_MISMATCH")
            driver = buf(128)
            call(lib, "nvmlSystemGetDriverVersion", [V,U], driver, len(driver))
            for i in range(n.value):
                h = V()
                call(lib, "nvmlDeviceGetHandleByIndex_v2", [U,P(V)], i,c.byref(h))
                name, uid = buf(128),buf(128)
                mem, pci = Memory(),Pci()
                call(lib, "nvmlDeviceGetName", [V,V,U], h,name,len(name))
                call(lib, "nvmlDeviceGetUUID", [V,V,U], h,uid,len(uid))
                call(lib, "nvmlDeviceGetMemoryInfo", [V,P(Memory)], h,c.byref(mem))
                call(lib, "nvmlDeviceGetPciInfo_v3", [V,P(Pci)], h,c.byref(pci))
                rows.append([i,string(name),string(uid),pci.bus_id.decode("ascii","strict"),
                             mem.total, string(driver),pci.domain,pci.bus,pci.device])
        finally:
            call(lib, "nvmlShutdown", [])
    else:
        call(lib, "cuInit", [U], 0, fail="INIT_FAILED")
        n = I()
        call(lib, "cuDeviceGetCount", [P(I)], c.byref(n))
        if n.value != (1 if mode == "masked" else 2): raise Rejected("COUNT_MISMATCH")
        for i in range(n.value):
            d = I()
            uid, name, pci = UUID(),buf(128),buf(32)
            call(lib, "cuDeviceGet", [P(I),I], c.byref(d),i)
            call(lib, "cuDeviceGetName", [V,I,I], name,len(name),d)
            call(lib, "cuDeviceGetUuid_v2", [P(UUID),I], c.byref(uid),d)
            call(lib, "cuDeviceGetPCIBusId", [V,I,I], pci,len(pci),d)
            hexid = bytes(uid.bytes).hex()
            uuid = "GPU-"+"-".join((hexid[:8],hexid[8:12],hexid[12:16],hexid[16:20],hexid[20:]))
            rows.append([i,string(name),uuid,string(pci)])
    print(json.dumps(rows))
except Rejected as e:
    print(str(e))
except BaseException:
    print("API_FAILED")
'''
RETRYABLE = {"LIBRARY_UNAVAILABLE", "INIT_FAILED"}
PROBE_FAILURES = RETRYABLE | {"API_FAILED", "COUNT_MISMATCH"}

def run_probe(mode, env, workspace, deadline):
    status, out, _ = bounded([sys.executable, "-I", "-S", "-c", PROBE, mode], env, workspace, deadline)
    if status != "OK":
        return status, None
    try:
        value = out.decode("ascii", "strict").strip()
        if value in PROBE_FAILURES:
            return value, None
        rows = json.loads(value)
        if not isinstance(rows, list):
            return "INVALID_ROWS", None
        return "OK", rows
    except (UnicodeError, ValueError):
        return "INVALID_ROWS", None

def canonical_uuid(s):
    if not isinstance(s,str) or not re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}",s):
        raise ValueError
    if int(s[4:].replace("-",""),16) == 0:
        raise ValueError
    return "GPU-"+s[4:].lower()

def canonical_pci(s):
    if not isinstance(s,str): raise ValueError
    m = re.fullmatch(r"([0-9a-fA-F]{4}|[0-9a-fA-F]{8}):([0-9a-fA-F]{2}):([0-9a-fA-F]{2})\.([0-7])",s)
    if m is None: raise ValueError
    p = tuple(int(x,16) for x in m.groups())
    if p[2] > 31 or p == (0,0,0,0): raise ValueError
    return p

def validate(rows, n, nvml=False):
    if not isinstance(rows,list) or len(rows) != n:
        raise ValueError
    identities = []
    drivers = set()
    for i,row in enumerate(rows):
        if not isinstance(row,list) or len(row) != (9 if nvml else 4): raise ValueError
        if type(row[0]) is not int or row[0]!=i or row[1]!="Tesla T4": raise ValueError
        uid,pci = canonical_uuid(row[2]),canonical_pci(row[3])
        if nvml:
            if type(row[4]) is not int or not 14000*1024**2<=row[4]<=16384*1024**2: raise ValueError
            if not isinstance(row[5],str) or not re.fullmatch(r"[0-9]{1,4}(?:\.[0-9]{1,4}){1,3}",row[5]): raise ValueError
            if any(type(x) is not int for x in row[6:9]) or tuple(row[6:9])!=pci[:3]: raise ValueError
            drivers.add(row[5])
        identities.append((uid,pci))
    if len({x[0] for x in identities}) != n or len({x[1] for x in identities}) != n: raise ValueError
    if nvml and len(drivers)!=1: raise ValueError
    return identities

def canonical_bus(pci):
    d, b, dev, f = pci
    return f"{d:08X}:{b:02X}:{dev:02X}.{f}"


def query(workspace, deadline, requested):
    home = workspace / "home"
    home.mkdir(mode=0o700)
    env = {"PATH": ":".join(SYSTEM_DIRS), "HOME": str(home), "TMPDIR": str(workspace),
           "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8", "LD_LIBRARY_PATH": SYSTEM_LIBS}
    status, rows = run_probe("nvml", env, workspace, deadline)
    if status != "OK":
        raise ProbeError("NVML_" + status)
    try:
        physical = validate(rows, 2, nvml=True)
    except ValueError:
        raise ProbeError("NVML_IDENTITY_INVALID") from None
    records = [{"physical_index": row[0], "uuid": uid, "pci_bus_id": canonical_bus(pci),
                "name": row[1], "vram_mib": row[4] // 1024**2, "driver": row[5]}
               for row, (uid, pci) in zip(rows, physical)]
    selected = physical[0]
    if requested not in ("0", selected[0]):
        raise ProbeError("MASK_NOT_SELECTED")
    status, rows = run_probe("cuda", env, workspace, deadline)
    if status != "OK":
        raise ProbeError("CUDA_" + status)
    try:
        identities = validate(rows, 2)
    except ValueError:
        raise ProbeError("CUDA_IDENTITY_INVALID") from None
    if set(identities) != set(physical):
        raise ProbeError("CUDA_NVML_PAIR_MISMATCH")
    status, rows = run_probe("masked", {**env, "CUDA_VISIBLE_DEVICES": selected[0]}, workspace, deadline)
    if status != "OK":
        raise ProbeError("MASKED_" + status)
    try:
        identities = validate(rows, 1)
    except ValueError:
        raise ProbeError("MASKED_IDENTITY_INVALID") from None
    if identities != [selected]:
        raise ProbeError("MASKED_PAIR_MISMATCH")
    if time.monotonic() >= deadline:
        raise ProbeError("QUERY_TIMEOUT")
    return {"physical": records, "selected": records[0]}


def receipt():
    if not enabled():
        raise ProbeError("EXPLICIT_MODE_REQUIRED")
    requested = os.environ.get("CUDA_VISIBLE_DEVICES")
    if requested != "0":
        try:
            if requested != canonical_uuid(requested):
                raise ValueError
        except ValueError:
            raise ProbeError("MASK_INVALID") from None
    expected = os.environ.get("QRC_EXPECTED_GPU_RECEIPT_SHA256")
    if expected is not None and not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise ProbeError("EXPECTED_RECEIPT_INVALID")
    root = private_root()
    deadline = time.monotonic() + BUDGET_SECONDS

    def interrupted(*_):
        raise ProbeError("QUERY_INTERRUPTED")

    previous = signal.signal(signal.SIGTERM, interrupted)
    try:
        with tempfile.TemporaryDirectory(prefix="qrc-gpu-probe-", dir=root) as tmp:
            result = query(Path(tmp), deadline, requested)
            canonical = json.dumps(result, sort_keys=True, separators=(",", ":")).encode("ascii")
            if expected is not None and hashlib.sha256(canonical).hexdigest() != expected:
                raise ProbeError("EXPECTED_RECEIPT_MISMATCH")
            return result
    finally:
        signal.signal(signal.SIGTERM, previous)


def selected():
    # The standalone bootstrap receipt has no pre-existing attestation.
    # Every evaluation-side selection must instead match that bootstrap.
    if not os.environ.get("QRC_EXPECTED_GPU_RECEIPT_SHA256"):
        raise ProbeError("EXPECTED_RECEIPT_REQUIRED")
    return receipt()["selected"]


def actual_selected():
    gpu = selected()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != gpu["uuid"]:
        raise ProbeError("MASK_NOT_BOUND")
    return [gpu["uuid"], gpu["pci_bus_id"], gpu["name"], str(gpu["vram_mib"]), gpu["driver"]]


def main():
    try:
        print(json.dumps(receipt(), sort_keys=True), flush=True)
    except ProbeError as e:
        print(str(e), file=sys.stderr)
        raise SystemExit(1) from None
    except BaseException:
        print("INTERNAL_FAILURE", file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
