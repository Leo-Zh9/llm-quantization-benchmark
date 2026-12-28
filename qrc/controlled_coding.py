"""OS-enforced Python child isolation for the separate controlled cohort.

The frozen scorer still constructs the same program and uses the same -I,
exit-code and 20-second semantics. No global subprocess monkeypatch.
Linux x86_64 Landlock ABI >=3 and libseccomp are mandatory; no fallback.
"""
import ctypes
import errno
import fcntl
import gzip
import json
import os
import platform
import resource
import subprocess
import sys
import sysconfig
import tempfile
import types
from pathlib import Path

VERSION = "landlock-seccomp-v1"
MEMORY = 512 * 1024**2
FILE_BYTES = 1024**2
TIMEOUT = 20
FDS = 64
# Linux UAPI (x86_64). Handle all filesystem rights through TRUNCATE.
CREATE, ADD, RESTRICT = 444, 445, 446
EXEC, WRITE, READ, DIR = 1, 2, 4, 8
REMOVE_DIR, REMOVE_FILE = 16, 32
MAKE_DIR, MAKE_REG = 128, 256
REFER, TRUNCATE = 8192, 16384
HANDLED = (1 << 15) - 1
# Default deny. No socket/clone/fork/vfork/kill/ptrace/mount/unshare/bpf,
# io_uring, kernel-module, keyring, device ioctl, or process-memory syscalls.
SYSCALLS = tuple("""
read write close fstat newfstatat stat lstat statx lseek mmap mprotect munmap
mremap madvise brk rt_sigaction rt_sigprocmask rt_sigreturn sigaltstack
access faccessat faccessat2 getcwd chdir
getdents getdents64 pread64 pwrite64 writev readv getrandom clock_gettime
clock_getres gettimeofday time nanosleep clock_nanosleep futex sched_yield
sched_getaffinity rseq set_tid_address set_robust_list arch_prctl getrlimit
sysinfo uname getpid getppid getuid geteuid getgid getegid getgroups gettid
umask dup dup2 dup3 pipe pipe2 poll ppoll select pselect6 epoll_create1
epoll_ctl epoll_wait epoll_pwait exit exit_group execve
mkdir mkdirat rmdir unlink unlinkat rename renameat renameat2
truncate ftruncate fsync fdatasync
""".split())


class IsolationError(RuntimeError):
    """Infrastructure failure, never a wrong answer."""


class Ruleset(ctypes.Structure):
    _fields_ = [("handled_access_fs", ctypes.c_uint64)]


class PathRule(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]


class ArgCompare(ctypes.Structure):
    _fields_ = [("arg", ctypes.c_uint), ("op", ctypes.c_int),
                ("datum_a", ctypes.c_uint64), ("datum_b", ctypes.c_uint64)]


def clean_env(cwd):
    return {"HOME": str(cwd), "TMPDIR": str(cwd), "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8",
            "PATH": "/nonexistent"}


def check_rc(rc, label):
    if rc < 0:
        raise IsolationError(label)
    return rc


def landlock(work):
    if sys.platform != "linux" or platform.machine() != "x86_64":
        raise IsolationError("unsupported isolation platform")
    libc = ctypes.CDLL(None, use_errno=True)
    abi = libc.syscall(CREATE, 0, 0, 1)
    if abi < 3:
        raise IsolationError("Landlock ABI >=3 required")
    # NO_NEW_PRIVS, irreversible in the child. Prevent privilege acquisition.
    check_rc(libc.prctl(38, 1, 0, 0, 0), "no_new_privs failed")
    attr = Ruleset(HANDLED)
    fd = check_rc(libc.syscall(CREATE, ctypes.byref(attr), ctypes.sizeof(attr), 0),
                  "Landlock ruleset failed")
    try:
        def allow(path, rights):
            path = Path(path).resolve(strict=True)
            parent = os.open(path, os.O_PATH | os.O_CLOEXEC)
            try:
                rule = PathRule(rights, parent)
                check_rc(libc.syscall(ADD, fd, 1, ctypes.byref(rule), 0), "Landlock rule failed")
            finally:
                os.close(parent)
        # No /proc, /dev, repository, home, user files, or broad root mount.
        allow(work, READ | DIR)
        allow(work / "scratch.bin", READ | WRITE | TRUNCATE)
        allow(sys.executable, READ | EXEC)
        runtime_dirs = {Path(sysconfig.get_path(kind)).resolve()
                        for kind in ("stdlib", "platstdlib")}
        runtime_dirs.update(p.resolve() for p in (Path("/lib/x86_64-linux-gnu"),
                            Path("/usr/lib/x86_64-linux-gnu"), Path("/usr/share/zoneinfo")) if p.is_dir())
        for path in runtime_dirs:
            allow(path, READ | DIR)
        library = Path(sysconfig.get_config_var("LIBDIR") or "/nonexistent") / (
            sysconfig.get_config_var("LDLIBRARY") or "nonexistent")
        if library.is_file():
            allow(library, READ)
        # The ELF interpreter may require execute permission, but no shell or
        # command binary is exposed. Read-only shared libraries remain usable.
        for path in (Path("/lib64/ld-linux-x86-64.so.2"), Path("/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2")):
            if path.is_file():
                allow(path, READ | EXEC)
        for path in (Path("/etc/ld.so.cache"), Path("/etc/localtime")):
            if path.is_file():
                allow(path, READ)
        check_rc(libc.syscall(RESTRICT, fd, 0), "Landlock enforce failed")
    finally:
        os.close(fd)
    return abi


def seccomp():
    # Load and resolve all symbols before the filesystem restriction.
    lib = ctypes.CDLL("libseccomp.so.2", use_errno=True)
    lib.seccomp_init.argtypes = [ctypes.c_uint32]
    lib.seccomp_init.restype = ctypes.c_void_p
    lib.seccomp_release.argtypes = [ctypes.c_void_p]
    lib.seccomp_load.argtypes = [ctypes.c_void_p]
    lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    lib.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    lib.seccomp_rule_add_array.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int,
                                         ctypes.c_uint, ctypes.POINTER(ArgCompare)]
    deny, permit = 0x00050000 | errno.EPERM, 0x7fff0000
    ctx = lib.seccomp_init(deny)
    if not ctx:
        raise IsolationError("seccomp init failed")
    try:
        for name in SYSCALLS:
            number = lib.seccomp_syscall_resolve_name(name.encode())
            if number >= 0:
                check_rc(lib.seccomp_rule_add(ctx, permit, number, 0), "seccomp allow rule failed")
        # O_PATH can obtain handles without read permission. Disallow it,
        # as well as arbitrary fcntl operations that could target other PIDs.
        for name, arg in (("open", 1), ("openat", 2)):
            number = lib.seccomp_syscall_resolve_name(name.encode())
            comparison = ArgCompare(arg, 7, os.O_PATH, 0)  # SCMP_CMP_MASKED_EQ
            check_rc(lib.seccomp_rule_add_array(ctx, permit, number, 1, ctypes.byref(comparison)),
                     "seccomp open rule failed")
        number = lib.seccomp_syscall_resolve_name(b"fcntl")
        for operation in (fcntl.F_GETFD, fcntl.F_SETFD, fcntl.F_GETFL, fcntl.F_SETFL):
            comparison = ArgCompare(1, 4, operation, 0)
            check_rc(lib.seccomp_rule_add_array(ctx, permit, number, 1, ctypes.byref(comparison)),
                     "seccomp descriptor rule failed")
        # Python/loader may query its own limits. Do not expose prlimit64 on
        # other PIDs; setting own limits cannot exceed the hard caps below.
        number = lib.seccomp_syscall_resolve_name(b"prlimit64")
        comparison = ArgCompare(0, 4, 0, 0)  # SCMP_CMP_EQ, pid == 0
        check_rc(lib.seccomp_rule_add_array(ctx, permit, number, 1, ctypes.byref(comparison)),
                 "seccomp self-limit rule failed")
        return lib, ctx
    except Exception:
        lib.seccomp_release(ctx)
        raise


def child(program, proof_fd):
    try:
        work = program.parent.resolve(strict=True)
        if Path.cwd().resolve() != work or program.resolve(strict=True) != program or not program.is_file():
            raise IsolationError("unsafe coding working directory")
        os.set_inheritable(proof_fd, False)
        lib, ctx = seccomp()
        try:
            landlock(work)
            for kind, value in ((resource.RLIMIT_AS, MEMORY), (resource.RLIMIT_FSIZE, FILE_BYTES),
                                (resource.RLIMIT_CPU, TIMEOUT), (resource.RLIMIT_NOFILE, FDS),
                                (resource.RLIMIT_CORE, 0), (resource.RLIMIT_NPROC, 0)):
                resource.setrlimit(kind, (value, value))
            check_rc(lib.seccomp_load(ctx), "seccomp enforce failed")
        finally:
            lib.seccomp_release(ctx)
        # The proof endpoint is CLOEXEC. The untrusted program cannot forge it.
        os.write(proof_fd, b"R")
        os.execve(sys.executable, [sys.executable, "-I", str(program)], clean_env(work))
    except BaseException:
        try:
            os.write(proof_fd, b"F")
        finally:
            os._exit(125)


def isolated_run(args, *, cwd, capture_output, timeout):
    if (args[:2] != [sys.executable, "-I"] or len(args) != 3
            or capture_output is not True or timeout != TIMEOUT):
        raise IsolationError("frozen scorer subprocess contract changed")
    work, program = Path(cwd).resolve(), Path(args[2]).resolve()
    if program.parent != work or not program.is_file():
        raise IsolationError("frozen scorer working directory changed")
    with (work / "scratch.bin").open("xb"):
        pass
    read_fd, write_fd = os.pipe2(os.O_CLOEXEC)
    process = None
    timed_out = False
    try:
        try:
            process = subprocess.Popen([sys.executable, "-I", str(Path(__file__).resolve()),
                                        str(program), str(write_fd)],
                cwd=work, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                env=clean_env(work), close_fds=True, pass_fds=(write_fd,))
        finally:
            os.close(write_fd)
        try:
            process.wait(timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            # No descendants are permitted; retain the outer deadline group.
            process.kill()
            process.wait()
        proof = os.read(read_fd, 2)
        if proof != b"R":
            raise IsolationError("coding child isolation setup failed")
        if timed_out:
            raise subprocess.TimeoutExpired(args, timeout)
        return subprocess.CompletedProcess(args, process.returncode, stdout=b"", stderr=b"")
    finally:
        os.close(read_fd)


def constrained_score(original, runner=isolated_run):
    # Clone only this function's namespace. The frozen scorer's program
    # construction, command, exception handling and exit test stay unchanged.
    namespace = dict(original.__globals__)
    namespace["subprocess"] = types.SimpleNamespace(run=runner, TimeoutExpired=subprocess.TimeoutExpired)
    return types.FunctionType(original.__code__, namespace, original.__name__, original.__defaults__, original.__closure__)


def check_program(source, expected=True):
    with tempfile.TemporaryDirectory(prefix="controlled-probe-") as d:
        program = Path(d) / "prog.py"
        program.write_text(source)
        try:
            outcome = isolated_run([sys.executable, "-I", str(program)], cwd=d,
                                   capture_output=True, timeout=TIMEOUT).returncode == 0
        except subprocess.TimeoutExpired:
            outcome = False
        if outcome is not expected:
            raise IsolationError("coding isolation behavior probe failed")


def clean_baseline(args, *, cwd, capture_output, timeout):
    # Only the trusted pinned canonical fixture is allowed to use this baseline.
    return subprocess.run(args, cwd=cwd, capture_output=capture_output, timeout=timeout,
                          env=clean_env(cwd), close_fds=True)


def preflight(original, items, humaneval_bytes):
    # Actual kernel probes run before any generation/inference. The secrets
    # below are synthetic, not user credentials; the outside file is a canary.
    with tempfile.TemporaryDirectory(prefix="controlled-canary-") as d:
        canary = Path(d) / "outside.txt"
        canary.write_text("outside")
        code = """import os, socket, sys, subprocess, pathlib, math, collections
assert math.isqrt(81) == 9 and collections.Counter('aba')['a'] == 2
assert set(os.environ) <= {'HOME','TMPDIR','LANG','LC_ALL','PATH'}
assert 'CUDA_VISIBLE_DEVICES' not in os.environ
assert pathlib.Path('scratch.bin').write_text('ok') == 2
assert pathlib.Path('scratch.bin').read_text() == 'ok'
def denied(action):
    try: action()
    except (OSError, PermissionError): return
    raise AssertionError('unexpected access')
denied(lambda: open('new-file', 'w'))
denied(lambda: open(CANARY).read())
denied(lambda: open(CANARY, 'w'))
denied(lambda: open('/proc/1/environ').read())
denied(lambda: os.listdir('/proc'))
denied(lambda: os.readlink('/proc/1/cwd'))
denied(lambda: os.open('/proc/1', os.O_PATH))
denied(lambda: os.kill(os.getppid(), 0))
denied(lambda: socket.socket())
denied(lambda: os.fork())
denied(lambda: subprocess.run([sys.executable, '-c', 'pass']))
denied(lambda: open('/dev/null'))
""".replace("CANARY", repr(str(canary)))
        check_program(code)
        if canary.read_text() != "outside":
            raise IsolationError("filesystem isolation canary changed")
    check_program("assert False", False)
    check_program("raise RuntimeError('expected')", False)
    check_program("while True: pass", False)
    source = {row["task_id"]: row for row in map(json.loads, gzip.decompress(humaneval_bytes).splitlines())}
    score = constrained_score(original)
    baseline = constrained_score(original, clean_baseline)
    if len(items) != 80 or len({item["task_id"] for item in items}) != 80:
        raise IsolationError("unexpected frozen coding fixtures")
    for item in items:
        canonical = source[item["task_id"]]
        if any(item[k] != canonical[k] for k in ("prompt", "entry_point", "test")):
            raise IsolationError("canonical fixture differs from frozen item")
        response = {"content": item["prompt"] + canonical["canonical_solution"]}
        # Trusted pinned upstream reference code only; never execute an
        # arbitrary model response outside the isolated scorer.
        if baseline(item, response) is not True or score(item, response) is not True:
            raise IsolationError("canonical fixture did not match frozen scoring")
    return {"version": VERSION, "canonical_fixtures": 80, "probes": "passed",
            "timeout_seconds": TIMEOUT, "memory_bytes": MEMORY, "file_bytes": FILE_BYTES,
            "max_fds": FDS, "network": "denied", "descendants": "denied",
            "filesystem": "one writable scratch file; runtime read only; no outside file reads"}


if __name__ == "__main__":
    child(Path(sys.argv[1]), int(sys.argv[2]))
