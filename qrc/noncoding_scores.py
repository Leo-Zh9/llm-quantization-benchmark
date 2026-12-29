"""Strict private-to-score-only derivative for the frozen five-suite cohorts.

No model inference or generated-code execution. The caller must independently
verify the actual source, GPU, build, model and generation provenance before
supplying the fixed metadata record. This module verifies schema, pins and
score evidence, not the authenticity of an asserted hardware measurement.
"""
import ctypes
import hashlib
import io
import json
import math
import os
import random
import re
import stat
import secrets
import zipfile
from pathlib import Path

CONTROLLED = "qwen3.5-2b-controlled-noncoding-v1"
QWEN = "qwen3-1.7b-noncoding-v1"
EXAONE = "exaone4-1.2b-noncoding-v1"
NEMOTRON = "nemotron-3-nano-4b-noncoding-v1"
K2 = "k2-horizon-0.9b-noncoding-v1"
ROLES = {CONTROLLED: ("reference", "k-none", "k-cal", "iq-none", "iq-cal", "reference-repeat"),
         QWEN: ("BF16", "Q8_0", "Q5_K_M", "Q4_K_M"),
         EXAONE: ("BF16", "Q8_0", "Q5_K_M", "Q4_K_M"),
         NEMOTRON: ("BF16", "Q8_0", "Q5_K_M", "Q4_K_M"),
         K2: ("BF16", "Q8_0", "Q5_K_M", "Q4_K_M")}
SUITES = ("math", "reasoning", "longctx", "tools", "instruct")
COUNTS = (120, 120, 36, 80, 80)
N = sum(COUNTS)
PROTOCOL_COMMIT = "2364eb03c00c73f265a77e86167308a75e0acbc9"
PROTOCOL_TREE = "c51f4a81bb076553e8b3ddd94810d2cccc0789c5"
BUILD = "b13350 (557d16642)"
INPUTS = {
    "coding": "0aae3e9dba12ec7582ce24424814a8c7e65c15c32c231eee00de71b986e682ea",
    "math": "e5283c7294c38a3526fa9e2e9f1681459b3b05fa5fcf8f9e0db9dd1128f73c4b",
    "reasoning": "d7005f60da4cd8e463f692082e903f550ad271e57cd095b3f95d3a115fb5a604",
    "longctx": "03f5a05308048d76441b5f664911f85b93fd84f682504f536c6056d832908add",
    "tools": "c1698e5a17af55ba995161fdf141e67cda780f40445a2c3f547ca03d43323336",
    "instruct": "358c060d303a7ab9b14d01a78ed106f8a110c3ce4dfa47f4c55d057e52fe1c28",
    "wikitext": "173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08",
}
SCORERS = {"suites.py": "6559bdf7283e680e16654b6a4932e90a8f1965ed32c23e30e5867629868ac57d",
           "ifeval.py": "1e349cc168526049bf3e4c87b51a53bcb72ad1695b371dab895da8cd9b30f9e9",
           "client.py": "054b273c4ef6df3874303647d7c299f96dd54152499f6a12183af455223c0041"}
COMPATIBILITY = {CONTROLLED: (417677, "d3e2281793c06cafcefc5b4b7bc0096dcfd9fd749ace0fc7717a7c3d17cdd90a"),
                 QWEN: (17530, "0bf70947907f30c617fac59eda64230b91f530c007f4344ba7066f8d9381d9b5"),
                 EXAONE: (3083, "61b341c6fc52eef67b566b34d1a3a1e52a4c8f6df5eacfd48e25dc1b9388f083"),
                 NEMOTRON: (3085, "6007c4ea769650569629317b4ab5ffcdd11b3dc1eb080895b1bcac63b0676deb"),
                 K2: (3043, "d579c66193f21414abc9b8a2ea7720301ecae707d1179b1cdbd1f54dca4bacba")}
REVISIONS = {CONTROLLED: "f6d5376be1edb4d416d56da11e5397a961aca8ae",
             QWEN: "d7f544eead698dbd1f15126ef60b45a1e1933222",
             EXAONE: "162446400ea4596377a3ce1d3ddffa32971af0a6",
             NEMOTRON: "8e81be55c5aa3d63bb82b6ceec62d50805d9e1bb",
             K2: "8935f25e917bdae94fb0878ca73811cf5503ffd1"}
QWEN_PINS = (
    (3447349568, "3412cc86f04dd7b49cb5fe05249690a95d643ee0f1f980cd5e777a8f40eb37f9"),
    (1834426944, "0becaa825564295d82e9af4d008bca5f8b7f5f73bf1c6a0b58f7c53ef26b47fd"),
    (1257880128, "b0949de5b2e06cbed6aa96517f9bd8afb334584b6f95ee83479292ff4bdd8ed3"),
    (1107409472, "b139949c5bd74937ad8ed8c8cf3d9ffb1e99c866c823204dc42c0d91fa181897"),
)
EXAONE_PINS = (
    (2563248416, "a8fb80177b4d16ac77d3ceb8fd4831058358ad4aee6fadc800e24797eef78b88"),
    (1363939616, "cc0b2a3f447e134cafd2853104d06227122cc280f4c9fee8c90172066174ef04"),
    (929616160, "8a7e39590e2686d990e6597f8dc95781aa084eb280c36ddd46d88dd759404972"),
    (812437792, "7b5e753540183ae4d56e6febd9b48cdd944de53386e6faa8f51c8f98cb2b47df"),
)
EXAONE_REFERENCE = (2563254720, "e2c36b923a77e0d39cd7b6c3da7a2e0b6738de5710be38995bde537dcc4428b0")
EXAONE_REPO = "LGAI-EXAONE/EXAONE-4.0-1.2B-GGUF"
EXAONE_LICENSE = "EXAONE AI Model License Agreement 1.2 - NC"
NEMOTRON_PINS = (
    (7957647392, "d830bc715fe0f307c8cc70f2e28b60541ce7533bb84b68306148439230c13cf2"),
    (4233679008, "81d4c5931c42f34789267445139dbdb196073760b99e11fbc7067fa2d2d7d629"),
    (3159586464, "6632af17955edf5b33fbe4a3aaa8764bd0fd867b9c4ff666fbe5eaf6713e6d4c"),
    (2900295712, "e515c9ceb10ae503db22a201fade92167f757510d1247a65987f8b6ae9e296e7"),
)
NEMOTRON_REFERENCE = (7957652256, "203196b90537942aee19c4d5e5b0d0820dad6311cd249add494e969b6b800db5")
NEMOTRON_REPO = "unsloth/NVIDIA-Nemotron-3-Nano-4B-GGUF"
NEMOTRON_LICENSE = "NVIDIA Nemotron Open Model License"
NEMOTRON_BINARIES = {
    "llama-server": "9ff475f0c128634f9bed3eabeb862cb6541557dc67f72901d11e3b5b7fa4c4e9",
    "llama-quantize": "ebfc4b062591e566ec3f9e65adc0786e2638b0fbb78fda54707aa1ca62af0837",
    "llama-bench": "54829d4542bddd8bb6b6636b3086c8b511236138c876e9e89f610f147f019386",
}
K2_PINS = (
    (2159424896, "371010db1807bb07b62e738422ee0de26c1e15a347f31108ed2c6e219095a8b8"),
    (1148614016, "741fb9ad263956c003883cb7caddeb14b4dfb9b4b67b5414ad12967e965dd547"),
    (773482880, "a2efdbbd55f8f6e2be983dcf570f406f0e4703d7027a4019b2388e686865e7fd"),
    (666184064, "78bff592aeba235c767c93a0bda5870d5a4a8dca21c2a2d502930dd3078c79f2"),
)
K2_REFERENCE = (2159429408, "59480dca77c9e961dd6d1efc85ee2419a5d2bc70d21b55c2f4aee3e63aa39709")
K2_REPO = "IFM/K2-Horizon-0.9B-GGUF"
K2_LICENSE = "Apache-2.0"
K2_BINARIES = {
    "llama-bench": "54829d4542bddd8bb6b6636b3086c8b511236138c876e9e89f610f147f019386",
    "llama-quantize": "ebfc4b062591e566ec3f9e65adc0786e2638b0fbb78fda54707aa1ca62af0837",
    "llama-server": "9ff475f0c128634f9bed3eabeb862cb6541557dc67f72901d11e3b5b7fa4c4e9",
}
CONTROLLED_SOURCE = (3775709216, "dc11be2ca4519954a3e4b013ef59497b5522209987d67891851113eda89619f1")
CONTROLLED_REFERENCE = (3775715232, "f35ef1206b83460c1f47de89bbe80f2733b77d05f6d9f23f8c06a37f114d266e")
CONTROLLED_LAYOUTS = {
    "k": {"assignment_sha256": "8d3cffc96ee154b65ca6350fb88c863199d6813eaf9bd4c4d25b98cdee048e15",
          "observed_sha256": "ec3912ff3daf9d5a8d3080f11608569f9f612554e2936b9f4fc18246835f23e7"},
    "iq": {"assignment_sha256": "0cde47c4ddd7609e5ec5791d78ca4a8a854a56f4db74bf7304158ef8c1cd71d8",
           "observed_sha256": "2ba653b568164d0f162f8b44eea9e564010b28e53980f2ee6856fdbed5da2411"},
}
CONTROLLED_BITS = (16.004665020174286, 5.398478012001082, 5.398478012001082,
                   4.940031629549622, 4.940031629549622, 16.004665020174286)
TRAIN_SHA = "6707892fa3788b5ab9ed78ab5ff37d9fe825f6011a2ad4fcd6a6d467f0e7da57"
MAX_RAW = 32 * 1024**2
MAX_ZIP = 512 * 1024
MAX_SUMMARY = 256 * 1024
DRAWS, SEED = 2000, 1234
CSV_HEADER = "suite_id,item_index,ok\n"


def require(c, message):
    if not c:
        raise ValueError(message)


def keys(value, expected):
    require(type(value) is dict and set(value) == set(expected), "unexpected schema fields")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(value, length=64):
    return type(value) is str and re.fullmatch(f"[0-9a-f]{{{length}}}", value) is not None and bool(value.strip("0"))


def integer(value, low, high):
    return type(value) is int and low <= value <= high


def number(value, low, high):
    return type(value) in (int, float) and math.isfinite(value) and low <= value <= high


def strict_json(data):
    def pairs(items):
        out = {}
        for k, v in items:
            require(k not in out, "duplicate JSON key")
            out[k] = v
        return out
    def invalid(_):
        raise ValueError("nonfinite JSON number")
    def finite_float(text):
        value = float(text)
        require(math.isfinite(value), "nonfinite JSON number")
        return value
    return json.loads(data, object_pairs_hook=pairs, parse_constant=invalid, parse_float=finite_float)


def canonical(value):
    return (json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("ascii")


def file_pin(value):
    keys(value, ("bytes", "sha256"))
    require(integer(value["bytes"], 1, 64 * 1024**3) and digest(value["sha256"]), "invalid file pin")


def protocol(cohort, source_commit, source_tree):
    require(cohort in ROLES and digest(source_commit, 40) and digest(source_tree, 40), "invalid source pins")
    result = {"schema_version": 1, "cohort": cohort, "source_commit": source_commit, "source_tree": source_tree,
            "protocol_commit": PROTOCOL_COMMIT, "protocol_tree": PROTOCOL_TREE, "build": BUILD,
            "model_repo": {CONTROLLED: "unsloth/Qwen3.5-2B-GGUF", QWEN: "unsloth/Qwen3-1.7B-GGUF",
                           EXAONE: EXAONE_REPO, NEMOTRON: NEMOTRON_REPO, K2: K2_REPO}[cohort],
            "model_revision": REVISIONS[cohort],
            "compatibility": {"bytes": COMPATIBILITY[cohort][0], "sha256": COMPATIBILITY[cohort][1]},
            "inputs": dict(INPUTS), "scorers": dict(SCORERS), "included_suites": list(range(1, 6)),
            "excluded_suites": [0], "coding_executed": False, "raw_regraded_privately": True,
            "suite_counts": list(COUNTS), "role_order": list(ROLES[cohort]),
            "total_requests": len(ROLES[cohort]) * N,
            "task": {"context": 32768, "slots": 4, "longctx_workers": 1, "temperature": 0,
                     "top_k": 1, "seed": 0, "reasoning": "off", "enable_thinking": False,
                     "fit": "off" if cohort == CONTROLLED else "on", "log_verbosity": 4},
            "kl_chunks": 40 if cohort == QWEN else None,
            "kl_full_offload_attested": False if cohort == QWEN else None,
            "throughput_full_offload_requested": True}
    if cohort in (EXAONE, NEMOTRON, K2):
        result["model_license"] = {EXAONE: EXAONE_LICENSE, NEMOTRON: NEMOTRON_LICENSE, K2: K2_LICENSE}[cohort]
    return result


def validate_provenance(cohort, p):
    extra = ("generation",) if cohort == CONTROLLED else ("reference_logits",) if cohort == QWEN else ()
    keys(p, ("gpu", "binaries", "roles", *extra))
    gpu = p["gpu"]
    keys(gpu, ("name", "physical_index", "vram_mib", "driver", "same_device_verified"))
    require(gpu["name"] == "Tesla T4" and type(gpu["physical_index"]) is int and gpu["physical_index"] == 0
            and integer(gpu["vram_mib"], 14000, 16384) and gpu["same_device_verified"] is True
            and type(gpu["driver"]) is str and re.fullmatch(r"[0-9]{1,4}(?:\.[0-9]{1,4}){1,3}", gpu["driver"]),
            "invalid GPU provenance")
    bins = ("llama-server", "llama-quantize", "llama-bench")
    if cohort == CONTROLLED:
        bins += ("llama-imatrix",)
    elif cohort == QWEN:
        bins += ("llama-perplexity",)
    keys(p["binaries"], bins)
    require(all(digest(x) for x in p["binaries"].values()), "invalid binary pins")
    if cohort == NEMOTRON:
        require(p["binaries"] == NEMOTRON_BINARIES, "Nemotron executable pins differ")
    if cohort == K2:
        require(p["binaries"] == K2_BINARIES, "K2 executable pins differ")
    require(type(p["roles"]) is list and len(p["roles"]) == len(ROLES[cohort]), "incomplete role provenance")
    for i, role in enumerate(p["roles"]):
        repeated = cohort == CONTROLLED and i == 5
        expected = ["role_id", "artifact", "task_layers", "native_json"]
        if not repeated:
            expected += ["vram_mib", "vram_layers", "bench"]
        if cohort == CONTROLLED:
            expected += ["packed_sha256", "bits_per_parameter"]
        else:
            expected += ["source_artifact"]
            if cohort == QWEN:
                expected += ["kl"]
        keys(role, expected)
        file_pin(role["artifact"])
        layers = {CONTROLLED: 25, QWEN: 29, EXAONE: 31, NEMOTRON: 43, K2: 29}[cohort]
        require(integer(role["role_id"], i, i) and integer(role["task_layers"], layers, layers)
                and integer(role["native_json"], 0, 80),
                "invalid task attestation")
        if not repeated:
            require(type(role["vram_mib"]) is list and len(role["vram_mib"]) == 2
                    and all(number(x, 1, gpu["vram_mib"]) for x in role["vram_mib"])
                    and type(role["vram_layers"]) is list and len(role["vram_layers"]) == 2
                    and all(integer(x, layers, layers) for x in role["vram_layers"]), "invalid VRAM attestation")
            bench = role["bench"]
            keys(bench, ("ngl", "pp512", "pp512_sd", "tg128", "tg128_sd"))
            require(integer(bench["ngl"], 99, 99) and all(number(bench[k], 0, 1e7) for k in
                    ("pp512", "pp512_sd", "tg128", "tg128_sd"))
                    and min(bench["pp512"], bench["tg128"]) > 0, "invalid throughput")
        if cohort == CONTROLLED:
            require(digest(role["packed_sha256"]) and type(role["bits_per_parameter"]) is float
                    and role["bits_per_parameter"] == CONTROLLED_BITS[i],
                    "invalid recipe role")
        elif cohort == QWEN:
            pin = role["source_artifact"]
            file_pin(pin)
            require((pin["bytes"], pin["sha256"]) == QWEN_PINS[i]
                    and (pin["sha256"] != role["artifact"]["sha256"] if i == 0 else pin == role["artifact"]),
                    "publisher or derived reference artifact pin differs")
            kl = role["kl"]
            keys(kl, ("ppl",) if i == 0 else ("ppl", "ppl_ratio", "kld_mean", "kld_p99", "kld_max", "same_top_p"))
            require(number(kl["ppl"], 1e-12, 1e12), "invalid PPL")
            if i:
                require(number(kl["ppl_ratio"], 1e-12, 1e12)
                        and number(kl["kld_max"], 0, 1e12)
                        and number(kl["kld_mean"], 0, kl["kld_max"])
                        and number(kl["kld_p99"], 0, kl["kld_max"])
                        and number(kl["same_top_p"], 0, 100), "invalid KL metrics")
        elif cohort == NEMOTRON:
            pin = role["source_artifact"]
            file_pin(pin)
            expected_local = NEMOTRON_REFERENCE if i == 0 else NEMOTRON_PINS[i]
            require((pin["bytes"], pin["sha256"]) == NEMOTRON_PINS[i]
                    and (role["artifact"]["bytes"], role["artifact"]["sha256"]) == expected_local,
                    "Nemotron model or converted reference differs")
        elif cohort == K2:
            pin = role["source_artifact"]
            file_pin(pin)
            expected_local = K2_REFERENCE if i == 0 else K2_PINS[i]
            require((pin["bytes"], pin["sha256"]) == K2_PINS[i]
                    and (role["artifact"]["bytes"], role["artifact"]["sha256"]) == expected_local,
                    "K2 model or converted reference differs")
        else:
            pin = role["source_artifact"]
            file_pin(pin)
            expected_local = EXAONE_REFERENCE if i == 0 else EXAONE_PINS[i]
            require((pin["bytes"], pin["sha256"]) == EXAONE_PINS[i]
                    and (role["artifact"]["bytes"], role["artifact"]["sha256"]) == expected_local,
                    "EXAONE model or converted reference differs")

    if cohort == QWEN:
        file_pin(p["reference_logits"])
        require(all(r["native_json"] > 0 for r in p["roles"]), "native compatibility missing")
    elif cohort in (EXAONE, NEMOTRON, K2):
        require(all(r["native_json"] > 0 for r in p["roles"]), "native compatibility missing")
    else:
        a, b = p["roles"][0], p["roles"][5]
        require(all(a[k] == b[k] for k in ("artifact", "packed_sha256", "bits_per_parameter"))
                and (a["artifact"]["bytes"], a["artifact"]["sha256"]) == CONTROLLED_REFERENCE
                and a["native_json"] > 0 and b["native_json"] > 0, "reference repeat differs")
        for left, right in ((1, 2), (3, 4)):
            a, b = p["roles"][left], p["roles"][right]
            require(a["artifact"]["sha256"] != b["artifact"]["sha256"]
                    and a["packed_sha256"] != b["packed_sha256"], "calibration artifacts not distinct")
        g = p["generation"]
        keys(g, ("manifest_sha256", "source_artifact", "train_sha256", "matrix_sha256",
                 "chunks", "chunk_size", "threads", "matrix_tensor_count", "matrix_completion_verified",
                 "no_reported_coverage_gaps", "layouts", "pair_counts"))
        file_pin(g["source_artifact"])
        require((g["source_artifact"]["bytes"], g["source_artifact"]["sha256"]) == CONTROLLED_SOURCE
                and g["train_sha256"] == TRAIN_SHA and digest(g["manifest_sha256"]) and digest(g["matrix_sha256"])
                and integer(g["chunks"], 128, 128) and integer(g["chunk_size"], 512, 512)
                and integer(g["threads"], 4, 4) and integer(g["matrix_tensor_count"], 1, 100000)
                and g["matrix_completion_verified"] is True and g["no_reported_coverage_gaps"] is True,
                "generation pins differ")
        keys(g["layouts"], ("k", "iq"))
        for value in g["layouts"].values():
            keys(value, ("assignment_sha256", "observed_sha256"))
            require(all(digest(x) for x in value.values()), "invalid layout pins")
        require(g["layouts"] == CONTROLLED_LAYOUTS, "controlled layout pins differ")
        keys(g["pair_counts"], ("k", "iq"))
        for value in g["pair_counts"].values():
            keys(value, ("total_tensors", "changed_quantized_tensors", "changed_nonquantized_tensors"))
            require(integer(value["total_tensors"], 320, 320)
                    and integer(value["changed_quantized_tensors"], 1, value["total_tensors"])
                    and integer(value["changed_nonquantized_tensors"], 0, 0), "invalid calibration contrast")


def open_directory(path):
    """Pin an absolute directory without following any path component symlink."""
    path = Path(path)
    require(path.is_absolute() and ".." not in path.parts, "unexpected directory path")
    fd = os.open("/", os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        for part in path.parts[1:]:
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=fd)
            os.close(fd)
            fd = child
    except BaseException:
        os.close(fd)
        raise
    return fd


def identity(info):
    return info.st_dev, info.st_ino


def unchanged(info, other):
    return (identity(info), info.st_mode, info.st_nlink, info.st_size, info.st_mtime_ns, info.st_ctime_ns) == (
        identity(other), other.st_mode, other.st_nlink, other.st_size, other.st_mtime_ns, other.st_ctime_ns)


def checked_read(fd, cap):
    info = os.fstat(fd)
    require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and 0 < info.st_size <= cap, "invalid private source file")
    with os.fdopen(os.dup(fd), "rb") as f:
        f.seek(0)
        data = f.read(cap + 1)
    require(len(data) == info.st_size <= cap and unchanged(info, os.fstat(fd)), "private source changed")
    return data, info


def strict_read(path, root, cap):
    path, root = Path(path), Path(root)
    require(path.is_absolute() and root.is_absolute() and ".." not in path.parts
            and path.is_relative_to(root) and path != root, "private source path not within scratch")
    fd = open_directory(root)
    try:
        parts = path.relative_to(root).parts
        for part in parts[:-1]:
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=fd)
            os.close(fd)
            fd = child
        # O_NONBLOCK avoids blocking on a swapped FIFO before fstat rejects it.
        try:
            source = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, dir_fd=fd)
        except OSError as e:
            raise ValueError("private source path not within scratch") from e
        try:
            data, info = checked_read(source, cap)
            require(unchanged(info, os.stat(parts[-1], dir_fd=fd, follow_symlinks=False)),
                    "private source changed")
            require_directory_current(path.parent, fd)
            return data
        finally:
            os.close(source)
    finally:
        os.close(fd)


def frozen_items():
    # Read the fixed five datasets only. Coding is hashed as static provenance,
    # not parsed, downloaded, requested or scored.
    root = Path(__file__).resolve().parents[1]
    for name, expected in SCORERS.items():
        require(sha((root / "qrc" / name).read_bytes()) == expected, "frozen scorer changed")
    for suite in ("coding", *SUITES):
        require(sha((root / "data" / f"{suite}.jsonl").read_bytes()) == INPUTS[suite], "frozen fixture changed")
    items = tuple([strict_json(line) for line in (root / "data" / f"{s}.jsonl").read_bytes().splitlines()] for s in SUITES)
    require(tuple(map(len, items)) == COUNTS, "frozen counts differ")
    return items


def item_id(item):
    return str(item.get("id") or item.get("task_id") or item.get("key"))


def native_json(rows):
    return sum(bool(row["tool_calls"]) and all(type(c) is dict and isinstance(c.get("name"), str)
        and bool(c["name"]) and type(c.get("arguments")) is dict and "__unparsed__" not in c["arguments"]
        for c in row["tool_calls"]) for row in rows)


def normalized_row(row):
    # Optional usage and finish_reason are returned as null by client.chat.
    # Arguments can be any parsed JSON value (including null), or the
    # __unparsed__ marker. Non-object arguments are model errors, not
    # infrastructure errors; the unchanged tool scorer handles them.
    require(all(row[k] is None or integer(row[k], 0, 2**31 - 1)
                for k in ("prompt_tokens", "completion_tokens"))
            and (row["finish"] is None or row["finish"] in ("stop", "length", "tool_calls", "content_filter", "function_call"))
            and type(row["tool_calls"]) is list, "invalid normalized response")
    for call in row["tool_calls"]:
        keys(call, ("name", "arguments"))
        require(type(call["name"]) is str, "invalid normalized tool name")


def project_private(root, paths, cohort):
    # Explicit function list: never use a generic SUITES selector.
    from . import suites
    scorers = (suites.math_score, suites.reasoning_score, suites.longctx_score,
               suites.tools_score, suites.instruct_score)
    items = frozen_items()
    require(type(paths) is list and len(paths) == len(ROLES[cohort]), "incomplete private role paths")
    require(all(type(x) is list and len(x) == len(SUITES) for x in paths), "incomplete private suite paths")
    require(len({Path(p) for role in paths for p in role}) == len(paths) * len(SUITES), "duplicate private outcome path")
    vectors, receipts, natives = [], [], []
    for role_paths in paths:
        require(type(role_paths) is list and len(role_paths) == len(SUITES), "incomplete private suite paths")
        values, hashes = [], []
        for i, path in enumerate(role_paths):
            raw = strict_read(path, root, MAX_RAW)
            rows = [strict_json(line) for line in raw.splitlines()]
            expected = items[i]
            require(len(rows) == COUNTS[i] and len(set(map(item_id, expected))) == COUNTS[i],
                    "wrong private count")
            results = []
            for row, item in zip(rows, expected):
                keys(row, ("id", "ok", "content", "content_chars", "tool_calls", "prompt_tokens",
                           "completion_tokens", "finish"))
                require(row["id"] == item_id(item) and type(row["ok"]) is bool
                        and type(row["content"]) is str and not row["content"].startswith("ERROR:")
                        and type(row["tool_calls"]) is list and type(row["content_chars"]) is int
                        and row["content_chars"] == len(row["content"]), "invalid private outcome")
                normalized_row(row)
                rescored = scorers[i](item, {"content": row["content"], "tool_calls": row["tool_calls"]})
                require(type(rescored) is bool and rescored == row["ok"], "private regrade differs")
                results.append(row["ok"])
            if SUITES[i] == "tools":
                natives.append(native_json(rows))
            values.append(results)
            hashes.append(sha(raw))
        vectors.append(values)
        receipts.append(hashes)
    return vectors, receipts, natives


def csv_bytes(role):
    require(type(role) is list and len(role) == 5, "invalid score vector")
    out = [CSV_HEADER]
    for sid, (values, count) in enumerate(zip(role, COUNTS), 1):
        require(type(values) is list and len(values) == count and all(type(x) is bool for x in values),
                "invalid outcomes")
        out.extend(f"{sid},{i},{int(ok)}\n" for i, ok in enumerate(values))
    return "".join(out).encode("ascii")


def read_csv(raw):
    lines = raw.decode("ascii").splitlines(keepends=True)
    require(len(lines) == N + 1 and lines[0] == CSV_HEADER, "invalid score CSV")
    offset, role = 1, []
    for sid, count in enumerate(COUNTS, 1):
        values = []
        for i, line in enumerate(lines[offset:offset+count]):
            require(line in (f"{sid},{i},0\n", f"{sid},{i},1\n"), "invalid score row")
            values.append(line[-2] == "1")
        role.append(values)
        offset += count
    require(csv_bytes(role) == raw, "noncanonical score CSV")
    return role


def mean(xs):
    return sum(xs) / len(xs)


def macro(role):
    return mean([mean(s) for s in role])


def analyze(cohort, values):
    ref = values[0]
    conditions = []
    for role in values:
        suites = []
        for a, b in zip(ref, role):
            suites.append({"correct": sum(b), "lost": sum(x and not y for x, y in zip(a, b)),
                           "gained": sum(not x and y for x, y in zip(a, b)),
                           "discordant": sum(x != y for x, y in zip(a, b))})
        conditions.append({"macro_accuracy_pct": 100 * macro(role), "correct": sum(map(sum, role)), "suites": suites})
    contrasts = {}
    if cohort == CONTROLLED:
        contrasts["k_cal_minus_none"] = [[b-a for a,b in zip(x,y)] for x,y in zip(values[1], values[2])]
        contrasts["iq_cal_minus_none"] = [[b-a for a,b in zip(x,y)] for x,y in zip(values[3], values[4])]
        contrasts["iq_minus_k_interaction"] = [[b-a for a,b in zip(x,y)]
            for x,y in zip(contrasts["k_cal_minus_none"], contrasts["iq_cal_minus_none"])]
        contrasts["reference_repeat_minus_reference"] = [[b-a for a,b in zip(x,y)] for x,y in zip(ref, values[5])]
    else:
        require(macro(ref) > 0, "zero reference accuracy")
        for i, role in enumerate(values):
            conditions[i]["retention_pct"] = 100 * macro(role) / macro(ref)
            if i:
                contrasts[str(i)] = [[b-a for a,b in zip(x,y)] for x,y in zip(ref, role)]
    rng = random.Random(SEED)
    draws = {k: [[] for _ in range(6)] for k in contrasts}
    for _ in range(DRAWS):
        indices = [[rng.randrange(n) for _ in range(n)] for n in COUNTS]
        for k, role in contrasts.items():
            sample = [mean([s[i] for i in idx]) for s, idx in zip(role, indices)]
            for series, val in zip(draws[k], [*sample, mean(sample)]):
                series.append(val)
    def interval(xs):
        xs = sorted(xs)
        return [100 * xs[math.floor((len(xs)-1)*.025)], 100 * xs[math.ceil((len(xs)-1)*.975)]]
    return {"conditions": conditions, "bootstrap": {"draws": DRAWS, "seed": SEED},
            "contrasts": {k: {"suite_pp": [100 * mean(s) for s in role], "macro_pp": 100 * macro(role),
                             "suite_interval_pp": [interval(x) for x in draws[k][:-1]],
                             "macro_interval_pp": interval(draws[k][-1])} for k, role in contrasts.items()}}


def compose(cohort, source_commit, source_tree, provenance, values, receipts, natives):
    validate_provenance(cohort, provenance)
    n = len(ROLES[cohort])
    require(all(type(x) is list and len(x) == n for x in (values, receipts, natives)), "incomplete derivative")
    csvs = [csv_bytes(role) for role in values]
    for h, role, native in zip(receipts, provenance["roles"], natives):
        require(type(h) is list and len(h) == 5 and all(digest(x) for x in h)
                and integer(native, 0, 80) and native == role["native_json"], "invalid private receipts")
    require(sum(values[0][3]) > 0 and (cohort != CONTROLLED or sum(values[5][3]) > 0), "reference tool correctness absent")
    summary = {**protocol(cohort, source_commit, source_tree), "provenance": provenance,
               "raw_sha256": receipts, "csv_sha256": [sha(x) for x in csvs],
               "analysis": analyze(cohort, values)}
    return {"summary.json": canonical(summary), **{f"{i}.csv": data for i, data in enumerate(csvs)}}


def verify_members(members, cohort, source_commit, source_tree):
    require(type(members) is dict and set(members) == {"summary.json", *(f"{i}.csv" for i in range(len(ROLES[cohort])))},
            "unexpected derivative members")
    raw = members["summary.json"]
    require(len(raw) <= MAX_SUMMARY, "oversized summary")
    summary = strict_json(raw)
    proto = protocol(cohort, source_commit, source_tree)
    keys(summary, (*proto, "provenance", "raw_sha256", "csv_sha256", "analysis"))
    require(canonical(summary) == raw and canonical({k: summary[k] for k in proto}) == canonical(proto),
            "derivative source/protocol differs")
    validate_provenance(cohort, summary["provenance"])
    values = [read_csv(members[f"{i}.csv"]) for i in range(len(ROLES[cohort]))]
    natives = [r["native_json"] for r in summary["provenance"]["roles"]]
    expected = compose(cohort, source_commit, source_tree, summary["provenance"], values, summary["raw_sha256"], natives)
    require(expected == members, "derived summary or CSV hash differs")
    return summary


def archive_bytes(members):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_STORED) as z:
        for name in sorted(members):
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_STORED
            info.create_system = 3
            info.external_attr = (stat.S_IFREG | 0o600) << 16
            z.writestr(info, members[name])
    return out.getvalue()


def verify_archive(raw, cohort, source_commit, source_tree):
    require(type(raw) is bytes and 0 < len(raw) <= MAX_ZIP, "invalid archive size")
    expected = {"summary.json", *(f"{i}.csv" for i in range(len(ROLES[cohort])))}
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        entries = z.infolist()
        require(len(entries) == len(expected) and {x.filename for x in entries} == expected,
                "archive member whitelist differs")
        for x in entries:
            require(not x.is_dir() and x.compress_type == zipfile.ZIP_STORED and x.compress_size == x.file_size
                    and x.file_size > 0 and x.file_size <= (MAX_SUMMARY if x.filename == "summary.json" else 8192),
                    "invalid archive member size")
        require(z.testzip() is None, "archive CRC differs")
        members = {x.filename: z.read(x) for x in entries}
    result = verify_members(members, cohort, source_commit, source_tree)
    require(raw == archive_bytes(members), "noncanonical archive bytes")
    return result


def derive_archive(root, paths, cohort, source_commit, source_tree, provenance):
    values, receipts, natives = project_private(root, paths, cohort)
    members = compose(cohort, source_commit, source_tree, provenance, values, receipts, natives)
    raw = archive_bytes(members)
    verify_archive(raw, cohort, source_commit, source_tree)
    return raw


def rename_fresh(fd, staged, output):
    # Linux Kaggle: same pinned directory, no overwrite fallback.
    libc = ctypes.CDLL(None, use_errno=True)
    rename = libc.renameat2
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    if rename(fd, os.fsencode(staged), fd, os.fsencode(output), 1) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))


def entry(fd, name):
    try:
        return os.stat(name, dir_fd=fd, follow_symlinks=False)
    except FileNotFoundError:
        return None


def remove_owned(fd, name, info):
    current = entry(fd, name)
    if current is not None and identity(current) == identity(info):
        os.unlink(name, dir_fd=fd)


def require_directory_current(path, fd):
    current = open_directory(path)
    try:
        require(identity(os.fstat(current)) == identity(os.fstat(fd)), "output directory changed")
    finally:
        os.close(current)


def publish_checked(raw, output, cohort, source_commit, source_tree):
    """Only verified safe bytes are ever written under the captured output root."""
    verify_archive(raw, cohort, source_commit, source_tree)
    output = Path(output)
    require(output.name == f"{cohort}-scores.zip" and output.is_absolute(), "unexpected output path")
    directory = open_directory(output.parent)
    staged = ".scores-only-" + secrets.token_hex(16)
    info = None
    installed = False
    try:
        require(entry(directory, output.name) is None, "unexpected output path")
        fd = os.open(staged, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
                     0o600, dir_fd=directory)
        try:
            info = os.fstat(fd)
            with os.fdopen(os.dup(fd), "wb") as f:
                f.write(raw)
                f.flush()
                os.fsync(f.fileno())
            checked, info = checked_read(fd, MAX_ZIP)
            require(checked == raw, "staged safe derivative differs")
            verify_archive(checked, cohort, source_commit, source_tree)
            current = entry(directory, staged)
            require(current is not None and unchanged(info, current), "staged output changed")
            require_directory_current(output.parent, directory)
            rename_fresh(directory, staged, output.name)
            installed = True
            current = entry(directory, output.name)
            require(current is not None and identity(current) == identity(info), "installed output changed")
            os.fsync(directory)
            current = entry(directory, output.name)
            require(current is not None and unchanged(os.fstat(fd), current), "installed output changed")
            final_bytes, _ = checked_read(fd, MAX_ZIP)
            require(final_bytes == raw, "installed output bytes changed")
            require_directory_current(output.parent, directory)
        finally:
            os.close(fd)
    except BaseException:
        if installed and info is not None:
            remove_owned(directory, output.name, info)
        raise
    finally:
        try:
            if info is not None:
                remove_owned(directory, staged, info)
        finally:
            os.close(directory)
    return {"bytes": len(raw), "sha256": sha(raw)}
