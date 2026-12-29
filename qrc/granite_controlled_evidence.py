"""Closed compatibility-only receipt for the Granite calibration replication."""

import hashlib
import json
import math
import re

COHORT = "granite4-h-1b-controlled-compat-v1"
MODEL = "granite-4.0-h-1b"
REPO = "unsloth/granite-4.0-h-1b-GGUF"
REVISION = "74f5511840300fdee7c70ccfc5bd57ecde0c8bbc"
LICENSE = "Apache-2.0"
BUILD = "b13350 (557d16642)"
SOURCE = (2928332384, "3a213822758f5caad0e400b1b5d788bb03d296974ab18fb900dfcd39bfb19e87")
SOURCE_FILE = "granite-4.0-h-1b-BF16.gguf"
TEMPLATE_SHA = "9524df67b77a7b25a2dfee898f75b316a157eb9d855b51e32aeac79d7c8a83ce"
TENSORS, PARAMETERS, BLOCKS, CONTEXT = 506, 1461538368, 40, 1048576
LAYERS = 41
LAYOUTS = {
    "k": {"variant": "Q4_K_M", "bytes": 901162560,
          "sha256": "fd3b85f09520df9d898e2bbcf5da22fc518dbf9d662bb52e214d946c72aafacc",
          "assignment_sha256": "2fcd7734f18ec0bbebdc0f0e9502d2a2d8e34aa8a094514a95f60d27f4b196c6",
          "observed_sha256": "44422a689353101b40c116443316ac493c1649a2b7ffeff4c8bcbdacf1db3ab1",
          "bits_per_parameter": 4.913099389806782},
    "iq": {"variant": "IQ4_XS", "bytes": 827486784,
           "sha256": "07f96c187f4e149603309672658dbcf5fa193e4f3cea2e44cd979f20456dc0ce",
           "assignment_sha256": "626e8416fc3013797b2261fdb5f578ef1d82f06327f05a2921e051542c0785c9",
           "observed_sha256": "110486c14b67cf7383cb5590ced6b0ee23da751d82048b5f8c08cb782359150e",
           "bits_per_parameter": 4.509821432207519},
}
REFERENCE_BITS = 16.00918738248273
# Exact observed quantized rows; token_embd.weight is the sole excluded head.
PAIR_TYPES = {
    "k": {"Q4_K": (186,186,72), "Q6_K": (23,22,0)},
    "iq": {"IQ4_XS": (208,208,72), "Q6_K": (1,0,0)},
}
ELIGIBLE, SSM_PROJECTIONS = 208,72
ROLES = ("reference", "k-none", "k-cal", "iq-none", "iq-cal")
FILES = ("reference-f16.gguf", "k-none.gguf", "k-cal.gguf", "iq-none.gguf", "iq-cal.gguf")
BINARIES = {
    "llama-server": "9ff475f0c128634f9bed3eabeb862cb6541557dc67f72901d11e3b5b7fa4c4e9",
    "llama-quantize": "ebfc4b062591e566ec3f9e65adc0786e2638b0fbb78fda54707aa1ca62af0837",
    "llama-imatrix": "96da8e397d9664902756133cb39e55b66614dace413bd8a648911a07421c2544",
    "llama-bench": "54829d4542bddd8bb6b6636b3086c8b511236138c876e9e89f610f147f019386",
}
TRAIN = (10940747, "6707892fa3788b5ab9ed78ab5ff37d9fe825f6011a2ad4fcd6a6d467f0e7da57")
CHUNKS, CHUNK_SIZE, THREADS = 128, 512, 4
MIN_FREE_BYTES = 18 * 1024**3
TASK_SETTINGS = {"context": 32768, "slots": 4, "longctx_workers": 1, "fit": "off",
                 "log_verbosity": 4, "reasoning": "off", "enable_thinking": False}
MAX_RECEIPT = 32768


def require(ok, message):
    if not ok:
        raise ValueError(message)


def canonical(x):
    return (json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                       allow_nan=False) + "\n").encode("ascii")


def strict_json(raw):
    def pairs(items):
        result = {}
        for k, v in items:
            require(k not in result, "duplicate receipt key")
            result[k] = v
        return result
    def invalid(_):
        raise ValueError("nonfinite receipt")
    def finite_float(raw):
        value = float(raw)
        require(math.isfinite(value), "nonfinite receipt")
        return value
    return json.loads(raw.decode("ascii", "strict"), object_pairs_hook=pairs,
                      parse_constant=invalid, parse_float=finite_float)


def digest(value, size=64):
    return type(value) is str and re.fullmatch(f"[a-f0-9]{{{size}}}", value) is not None and bool(value.strip("0"))


def integer(value, lo, hi):
    return type(value) is int and lo <= value <= hi


def keys(value, expected):
    require(type(value) is dict and set(value) == set(expected), "unexpected receipt fields")


def pin(pair):
    return {"bytes": pair[0], "sha256": pair[1]}


def check_pin(value):
    keys(value, ("bytes", "sha256"))
    require(integer(value["bytes"], 1, 8_000_000_000) and digest(value["sha256"]), "bad artifact pin")


def fixed(commit, tree):
    require(digest(commit, 40) and digest(tree, 40), "invalid source pins")
    return {"schema_version": 1, "cohort": COHORT, "status": "compatibility_only",
            "source_commit": commit, "source_tree": tree, "model_repo": REPO,
            "model_revision": REVISION, "license": LICENSE, "build": BUILD,
            "architecture": "granitehybrid", "blocks": BLOCKS, "parameters": PARAMETERS,
            "tensors": TENSORS, "context_length": CONTEXT, "template_sha256": TEMPLATE_SHA,
            "source_artifact": pin(SOURCE), "layouts": LAYOUTS, "train": pin(TRAIN),
            "binaries": BINARIES, "task_settings": TASK_SETTINGS, "total_requests": 436,
            "coding_executed": False, "grading_allowed": False, "kl_measured": False,
            "raw_exported": False}


def validate(raw, commit, tree):
    require(type(raw) is bytes and 0 < len(raw) <= MAX_RECEIPT, "invalid receipt bound")
    value = strict_json(raw)
    const = fixed(commit, tree)
    keys(value, (*const, "gpu", "calibration", "pairs", "roles"))
    require(canonical(value) == raw and canonical({k:value[k] for k in const}) == canonical(const),
            "receipt protocol differs")
    gpu = value["gpu"]
    keys(gpu, ("name", "physical_count", "physical_index", "vram_mib", "driver", "same_device_verified"))
    require(gpu["name"] == "Tesla T4" and integer(gpu["physical_count"],2,2)
            and integer(gpu["physical_index"],0,0) and integer(gpu["vram_mib"],14000,16384)
            and type(gpu["driver"]) is str and re.fullmatch(r"[0-9]{1,4}(?:\.[0-9]{1,4}){1,3}",gpu["driver"])
            and gpu["same_device_verified"] is True, "invalid GPU receipt")
    cal = value["calibration"]
    keys(cal, ("artifact","chunks","chunk_size","threads","matrix_tensor_count",
               "completion_verified","no_reported_coverage_gaps","layers",
               "logical_entries","logical_shape_sha256","positive_count_entries",
               "nonquantized_entries","excluded_quantized_entries"))
    check_pin(cal["artifact"])
    require(integer(cal["chunks"],CHUNKS,CHUNKS) and integer(cal["chunk_size"],CHUNK_SIZE,CHUNK_SIZE)
            and integer(cal["threads"],THREADS,THREADS) and integer(cal["matrix_tensor_count"],1,100000)
            and integer(cal["logical_entries"],ELIGIBLE,TENSORS)
            and cal["matrix_tensor_count"]==4*cal["logical_entries"]
            and integer(cal["positive_count_entries"],cal["logical_entries"],cal["logical_entries"])
            and digest(cal["logical_shape_sha256"])
            and integer(cal["nonquantized_entries"],0,TENSORS-209)
            and integer(cal["excluded_quantized_entries"],0,1)
            and cal["logical_entries"]==ELIGIBLE+cal["nonquantized_entries"]+cal["excluded_quantized_entries"]
            and cal["completion_verified"] is True and cal["no_reported_coverage_gaps"] is True
            and integer(cal["layers"],LAYERS,LAYERS), "calibration evidence differs")
    pairs = value["pairs"]
    keys(pairs, ("k","iq"))
    for label,row in pairs.items():
        keys(row, ("total_tensors","changed_quantized_tensors","changed_nonquantized_tensors",
                   "eligible_quantized_tensors","covered_eligible_tensors","changed_eligible_tensors",
                   "ssm_projection_tensors","ssm_covered_tensors","ssm_changed_tensors","by_type"))
        require(integer(row["total_tensors"],TENSORS,TENSORS)
                and integer(row["changed_quantized_tensors"],1,209)
                and integer(row["changed_nonquantized_tensors"],0,0)
                and integer(row["eligible_quantized_tensors"],ELIGIBLE,ELIGIBLE)
                and integer(row["covered_eligible_tensors"],ELIGIBLE,ELIGIBLE)
                and integer(row["changed_eligible_tensors"],0,ELIGIBLE)
                and integer(row["ssm_projection_tensors"],SSM_PROJECTIONS,SSM_PROJECTIONS)
                and integer(row["ssm_covered_tensors"],SSM_PROJECTIONS,SSM_PROJECTIONS)
                and integer(row["ssm_changed_tensors"],0,SSM_PROJECTIONS), "invalid pair evidence")
        kinds=row["by_type"]
        keys(kinds,PAIR_TYPES[label])
        for kind,(total,eligible,ssm) in PAIR_TYPES[label].items():
            item=kinds[kind]
            keys(item,("quantized","eligible","covered_eligible","excluded_with_entry","changed",
                       "changed_eligible","ssm_eligible","ssm_covered","ssm_changed"))
            require(integer(item["quantized"],total,total) and integer(item["eligible"],eligible,eligible)
                    and integer(item["covered_eligible"],eligible,eligible)
                    and integer(item["excluded_with_entry"],0,total-eligible)
                    and integer(item["changed"],0,total)
                    and integer(item["changed_eligible"],max(0,item["changed"]-(total-eligible)),
                                min(eligible,item["changed"]))
                    and integer(item["ssm_eligible"],ssm,ssm) and integer(item["ssm_covered"],ssm,ssm)
                    and integer(item["ssm_changed"],max(0,item["changed_eligible"]-(eligible-ssm)),
                                min(ssm,item["changed_eligible"])), "invalid per-type coverage")
        sums={"changed":"changed_quantized_tensors","changed_eligible":"changed_eligible_tensors",
              "ssm_changed":"ssm_changed_tensors"}
        require(all(sum(item[src] for item in kinds.values())==row[dst] for src,dst in sums.items())
                and sum(item["excluded_with_entry"] for item in kinds.values())==cal["excluded_quantized_entries"],
                "pair coverage totals differ")
    roles = value["roles"]
    require(type(roles) is list and len(roles)==len(ROLES), "invalid role count")
    for i, (role,row) in enumerate(zip(ROLES,roles)):
        keys(row, ("role","artifact","packed_sha256","bits_per_parameter","task_layers",
                   "tools_count","native_json","structured","reference_correct_nonzero",
                   "longctx_count","vram_layers","bench_full_request"))
        check_pin(row["artifact"])
        expected_bits = REFERENCE_BITS if i==0 else LAYOUTS[role.split("-")[0]]["bits_per_parameter"]
        require(row["role"]==role and digest(row["packed_sha256"])
                and type(row["bits_per_parameter"]) is float and row["bits_per_parameter"]==expected_bits
                and integer(row["task_layers"],LAYERS,LAYERS) and integer(row["tools_count"],80,80)
                and integer(row["native_json"],0,80) and integer(row["structured"],row["native_json"],80)
                and integer(row["longctx_count"],36 if i==0 else 0,36 if i==0 else 0)
                and (row["reference_correct_nonzero"] is True and row["native_json"]>0 if i==0
                     else row["reference_correct_nonzero"] is None)
                and type(row["vram_layers"]) is list and len(row["vram_layers"])==2
                and all(integer(x,LAYERS,LAYERS) for x in row["vram_layers"])
                and row["bench_full_request"] is True, "invalid role compatibility")
    require(roles[0]["artifact"]["sha256"] != SOURCE[1], "reference must be regenerated")
    require(len({r["artifact"]["sha256"] for r in roles})==len(roles), "reused artifact")
    for left,right in ((1,2),(3,4)):
        require(roles[left]["packed_sha256"] != roles[right]["packed_sha256"], "calibration payload unchanged")
    return value
