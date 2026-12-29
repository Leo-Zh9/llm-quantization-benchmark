"""Generate and verify the Qwen 2B controlled recipe; never run the grader."""
import argparse
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import time
import zipfile
from pathlib import Path

from . import config, data, gguf_metadata, llama

MODEL = "qwen3.5-2b"
REVISION = "f6d5376be1edb4d416d56da11e5397a961aca8ae"
BUILD = "b13350 (557d16642)"
TRAIN_MEMBER = "wikitext-2-raw/wiki.train.raw"
TRAIN_SHA = "6707892fa3788b5ab9ed78ab5ff37d9fe825f6011a2ad4fcd6a6d467f0e7da57"
TRAIN_BYTES = 10_940_747
CHUNKS = 128
CONTEXT = 512
THREADS = 4
RECIPES = {"k": "Q4_K_M", "iq": "IQ4_XS"}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def payload_hashes(path, header):
    sizes = {name: (block, width) for name, block, width in gguf_metadata.BLOCKS.values()}
    hashes = {}
    # Hash only tensor bytes, in name order. Different matrix metadata alone
    # does not demonstrate that the calibrated weights changed.
    with path.open("rb") as stream:
        for t in sorted(header["tensors"], key=lambda row: row["name"]):
            digest = hashlib.sha256()
            block, width = sizes[t["type"]]
            remaining = t["params"] // block * width
            stream.seek(header["header_bytes"] + t["offset"])
            while remaining:
                chunk = stream.read(min(remaining, 1024 * 1024))
                if not chunk:
                    raise ValueError("truncated tensor payload")
                digest.update(chunk)
                remaining -= len(chunk)
            hashes[t["name"]] = digest.hexdigest()
    return hashes


def packed_sha(hashes):
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def compare_payloads(header, none, cal):
    tensors = tensor_map(header)
    if set(none) != set(cal) or set(none) != set(tensors):
        raise ValueError("payload hash names do not match descriptors")
    changed = {}
    totals = {}
    for name, (_, kind) in tensors.items():
        totals[kind] = totals.get(kind, 0) + 1
        if none[name] != cal[name]:
            changed.setdefault(kind, []).append(name)
    return {"total_tensors_by_type": totals,
            "changed_tensors_by_type": {kind: len(names) for kind, names in changed.items()},
            "changed_names_by_type": changed}


def require_payload_contrast(comparison):
    changed = comparison["changed_tensors_by_type"]
    if any(kind in changed for kind in ("F32", "F16", "BF16")):
        raise ValueError("nonquantized tensor bytes changed within calibration pair")
    if not changed:
        raise ValueError("no quantized tensor payload changed within calibration pair")


def require_train(path):
    if path.stat().st_size != TRAIN_BYTES or sha(path) != TRAIN_SHA:
        raise ValueError("calibration train checksum/length mismatch")


def calibration_text(path, archive):
    with zipfile.ZipFile(archive) as z:
        # Read the exact pinned member only. Never extract the test split.
        info = z.getinfo(TRAIN_MEMBER)
        if info.file_size != TRAIN_BYTES:
            raise ValueError("invalid calibration split size")
        path.write_bytes(z.read(info))
    require_train(path)


def local_header(path, *, model_metadata=False):
    with path.open("rb") as stream:
        return gguf_metadata.summarize(stream.read(gguf_metadata.PREFIX_BYTES), path.stat().st_size,
                                       model_metadata=model_metadata)


def canonical_shape(dims):
    # b13350 gguf.cpp:write_tensor_meta always serializes GGML_MAX_DIMS
    # axes. Older input GGUFs may omit trailing singleton axes. Their
    # implicit extents are one, not zero; preserve axis order and sizes.
    if not 1 <= len(dims) <= 4 or any(type(n) is not int or n <= 0 for n in dims):
        raise ValueError("invalid tensor dimensions")
    return tuple(dims) + (1,) * (4 - len(dims))


def tensor_map(header):
    rows = header["tensors"]
    result = {t["name"]: (canonical_shape(t["dims"]), t["type"]) for t in rows}
    if len(result) != len(rows) or not result:
        raise ValueError("duplicate or absent tensors")
    return result


def require_shapes(source, target):
    if {k: d for k, (d, _) in tensor_map(source).items()} != {
            k: d for k, (d, _) in tensor_map(target).items()}:
        raise ValueError("tensor names or shapes changed")


def assignment(header):
    # The pinned parser lowercases expressions and reads whitespace-delimited
    # tokens. Restrict the known Qwen names so anchors cannot be ambiguous.
    rows = tensor_map(header)
    if any(not re.fullmatch(r"[a-z0-9_.]+", name) for name in rows):
        raise ValueError("unsupported tensor name")
    return "".join(f"^{re.escape(name)}$={kind}\n"
                   for name, (_, kind) in sorted(rows.items()))


def verify_output(expected, produced, calibrated):
    if tensor_map(expected) != tensor_map(produced):
        raise ValueError("quantizer substituted a tensor name, shape or type")
    if expected["bits_per_parameter"] != produced["bits_per_parameter"]:
        raise ValueError("packed bits per parameter changed")
    meta = produced["metadata"]
    prefix = "quantize.imatrix."
    if calibrated:
        if (meta.get(prefix + "file") != "calibration.gguf"
                or meta.get(prefix + "dataset") != "wiki.train.raw"
                or meta.get(prefix + "chunks_count") != CHUNKS
                or not isinstance(meta.get(prefix + "entries_count"), int)
                or meta[prefix + "entries_count"] <= 0):
            raise ValueError("missing or unexpected calibration metadata")
    elif any(key.startswith(prefix) for key in meta):
        raise ValueError("uncalibrated output contains matrix metadata")


def check_matrix_log(log):
    found = re.findall(r"computing over (\d+) chunks, n_ctx=(\d+), batch_size=(\d+), n_seq=(\d+)", log)
    if found != [(str(CHUNKS), str(CONTEXT), str(CONTEXT), "1")]:
        raise ValueError("unexpected calibration chunk/context/batch count")
    return {"announced_chunks": CHUNKS, "nominal_token_positions": CHUNKS * CONTEXT,
            "context": CONTEXT, "batch": CONTEXT, "sequences": 1}


def imatrix_args(tool, reference, train, matrix):
    # b13350 emits the required final-save marker at debug verbosity (5).
    return [tool, "-m", reference, "-f", train, "-o", matrix,
            "-c", CONTEXT, "-b", CONTEXT, "--chunks", CHUNKS,
            "-ngl", 99, "-t", THREADS, "-lv", 5]


def coverage_warnings(log):
    return [line.strip() for line in log.splitlines()
            if re.search(r"has partial data|no data for tensor|quantizable tensors have no imatrix data|"
                         r"missing (?:importance matrix|imatrix)|no imatrix data",
                         line, re.IGNORECASE)]


def verify_matrix(header, log, matrix):
    record = check_matrix_log(log)
    metadata = header["metadata"]
    count = metadata.get("imatrix.chunk_count")
    size = metadata.get("imatrix.chunk_size")
    datasets = metadata.get("imatrix.datasets")
    saves = [{"chunks": int(chunks), "file": path.strip()} for chunks, path in
             re.findall(r"stored collected data after (\d+) chunks in (.+)", log)]
    record.update({"matrix_metadata": metadata, "save_events": saves,
                   "matrix_tensor_count": len(header["tensors"]),
                   "recorded_chunks": count, "recorded_chunk_size": size,
                   "coverage_warnings": coverage_warnings(log)})
    complete = (metadata.get("general.type") == "imatrix" and count == CHUNKS and size == CONTEXT
                and datasets == [str(matrix.with_name("wiki.train.raw"))]
                and any(row["chunks"] == CHUNKS and row["file"] == str(matrix) for row in saves))
    record["completion_evidence"] = "matrix metadata and final save log agree" if complete else "incomplete"
    return record, complete


def build_from_log(log):
    # All three tools call llama_print_build_info at the pinned revision.
    matches = re.findall(r"build (\d+), commit ([0-9a-f]+)", log)
    if not matches:
        return None
    builds = {f"b{number} ({commit})" for number, commit in matches}
    if len(builds) != 1:
        raise ValueError("conflicting llama.cpp build identifiers in log")
    return builds.pop()


def require_build(log):
    if build_from_log(log) != BUILD:
        raise ValueError("missing or unexpected llama.cpp build identifier")


def selected_gpu():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise ValueError("set CUDA_VISIBLE_DEVICES=0 for the single-GPU preflight")
    from . import gpu_probe
    if gpu_probe.enabled():
        row = gpu_probe.selected()
        os.environ["CUDA_VISIBLE_DEVICES"] = row["uuid"]
        return {**row, "cuda_visible_devices_requested": "0", "cuda_visible_devices": row["uuid"]}
    result = subprocess.run(["nvidia-smi", "-i", "0",
                             "--query-gpu=index,uuid,pci.bus_id,name,memory.total,driver_version",
                             "--format=csv,noheader,nounits"], check=True,
                            capture_output=True, text=True, timeout=15)
    rows = result.stdout.strip().splitlines()
    if len(rows) != 1:
        raise ValueError("expected one selected physical GPU")
    index, uuid, bus, name, memory, driver = [part.strip() for part in rows[0].split(",")]
    if index != "0" or not uuid.startswith("GPU-"):
        raise ValueError("unexpected physical GPU selection")
    # CUDA enumeration need not match nvidia-smi indexing. Select the exact UUID
    # returned for physical GPU 0 so the logged device is the actual device.
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    return {"physical_index": 0, "uuid": uuid, "pci_bus_id": bus, "name": name,
            "vram_mib": int(memory), "driver": driver,
            "cuda_visible_devices_requested": "0", "cuda_visible_devices": uuid}


def pinned_source(m, directory):
    from huggingface_hub import get_hf_file_metadata, hf_hub_download, hf_hub_url
    name = m.quants[m.reference]
    url = hf_hub_url(m.repo, name, revision=REVISION)
    meta = get_hf_file_metadata(url, token=False)
    if meta.commit_hash != REVISION or not re.fullmatch(r"[0-9a-f]{64}", meta.etag or ""):
        raise ValueError("source does not resolve to a pinned LFS hash")
    path = Path(hf_hub_download(m.repo, name, revision=REVISION,
                                local_dir=directory, token=False))
    if path.stat().st_size != meta.size or sha(path) != meta.etag:
        raise ValueError("downloaded source checksum/length mismatch")
    return path, {"repo": m.repo, "revision": REVISION, "filename": name,
                  "sha256": meta.etag, "bytes": meta.size}


def execute(out, budget_minutes=105):
    if not 90 <= budget_minutes <= 110:
        raise ValueError("generation budget must be 90 to 110 minutes")
    deadline = time.monotonic() + budget_minutes * 60
    m = config.load_model(MODEL)
    if m.revision != REVISION or m.reference != "BF16":
        raise ValueError("controlled model pin changed")
    if llama.CPU:
        raise ValueError("use a single GPU for this preflight")
    physical_gpu = selected_gpu()
    llama.require_gpu()
    tools = {name: Path(config.exe(name)).resolve(strict=True)
             for name in ("llama-server", "llama-imatrix", "llama-quantize")}
    if len({path.parent for path in tools.values()}) != 1:
        raise ValueError("use all three tools from the same build directory")
    if shutil.disk_usage(out.parent).free < 18 * 1024**3:
        raise ValueError("need 18 GiB free for source and four conditions")
    out.mkdir(exist_ok=False)
    manifest = {"cohort": "qwen3.5-2b-controlled-recipes-v1", "status": "running",
                "expected_build": BUILD, "gpu": physical_gpu, "threads": THREADS,
                "budget_minutes": budget_minutes, "grading_allowed": False,
                "coverage_scope": "reported gaps only; quantizer excludes embedding/output weights from missing-data warnings",
                "tools": {name: {"path": str(path), "sha256": sha(path), "build": None}
                          for name, path in tools.items()}, "commands": [],
                "shape_comparison": "four ordered positive extents; omitted trailing axes are one",
                "headers_before_validation": {}, "outputs": {}}

    def save():
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    def record_header(name, header):
        # Preserve original serialized extents; derived shape equality
        # must not erase the evidence needed to diagnose a failed gate.
        manifest["headers_before_validation"][name] = header
        save()

    def remaining_time():
        remaining = int(deadline - time.monotonic())
        if remaining <= 0:
            raise TimeoutError("generation session budget exhausted")
        return remaining

    def command(name, args, timeout):
        timeout = min(timeout, remaining_time())
        manifest["commands"].append({"args": list(map(str, args)), "log": name + ".log",
                                     "timeout_seconds": timeout})
        save()
        with (out / (name + ".log")).open("w") as log:
            subprocess.run(list(map(str, args)), stdout=log, stderr=subprocess.STDOUT,
                           check=True, timeout=timeout)
        return (out / (name + ".log")).read_text(errors="replace")

    def attest(tool, log, command_name):
        require_build(log)
        recorded = manifest["tools"][tool]
        if sha(tools[tool]) != recorded["sha256"]:
            raise ValueError("tool binary changed during generation")
        recorded["build"] = BUILD
        recorded.setdefault("build_evidence", []).append(command_name + ".log")
        save()

    def describe(name, path, header):
        hashes = payload_hashes(path, header)
        manifest["outputs"][name] = {"path": path.name, "sha256": sha(path),
                                     "packed_sha256": packed_sha(hashes), "tensor_sha256": hashes, "header": header}
        save()

    try:
        save()
        for tool in ("llama-server", "llama-imatrix"):
            name = tool + "-version"
            attest(tool, command(name, [tools[tool], "--version"], 30), name)
        # quantize has no --version switch in b13350. It calls the same build
        # info printer immediately before each quantization; attest those logs.
        source, manifest["source"] = pinned_source(m, out / "source")
        source_header = local_header(source)
        record_header("source", source_header)
        if not {kind for _, kind in tensor_map(source_header).values()} <= {"BF16", "F32"}:
            raise ValueError("unexpected source precision")
        if any(key.startswith("quantize.imatrix.") for key in source_header["metadata"]):
            raise ValueError("source has calibration metadata")
        layouts = {key: gguf_metadata.fetch_header(m, quant) for key, quant in RECIPES.items()}
        for key, header in layouts.items():
            record_header(key + "-observed", header)
            require_shapes(source_header, header)
            (out / f"{key}-layout.txt").write_text(assignment(header))
            (out / f"{key}-observed.json").write_text(json.dumps(header, indent=2) + "\n")
        manifest["layouts"] = {key: {"observed_variant": RECIPES[key],
                                      "assignment_sha256": sha(out / f"{key}-layout.txt"),
                                      "observed_sha256": sha(out / f"{key}-observed.json")}
                               for key in layouts}
        reference = out / "reference-f16.gguf"
        quantize = tools["llama-quantize"]
        attest("llama-quantize",
               command("reference", [quantize, source, reference, "F16", THREADS], 1200),
               "reference")
        reference_header = local_header(reference)
        record_header("reference", reference_header)
        require_shapes(source_header, reference_header)
        if not {kind for _, kind in tensor_map(reference_header).values()} <= {"F16", "F32"}:
            raise ValueError("unexpected reference precision")
        describe("reference", reference, reference_header)
        train = out / "wiki.train.raw"
        calibration_text(train, io.BytesIO(data.get(data.SOURCES["wikitext"])))
        matrix = out / "calibration.gguf"
        log = command("imatrix", imatrix_args(tools["llama-imatrix"], reference, train, matrix), 2400)
        if sha(tools["llama-imatrix"]) != manifest["tools"]["llama-imatrix"]["sha256"]:
            raise ValueError("imatrix binary changed during generation")
        matrix_record, complete = verify_matrix(local_header(matrix), log, matrix)
        manifest["calibration"] = {"source": data.SOURCES["wikitext"], "member": TRAIN_MEMBER,
                                    "text_sha256": sha(train), "matrix_sha256": sha(matrix),
                                    **matrix_record}
        save()
        if not complete:
            manifest["status"] = "partial_calibration"
            raise ValueError("calibration completion not independently evidenced")
        if matrix_record["coverage_warnings"]:
            manifest["status"] = "partial_calibration"
            raise ValueError("matrix collection reports partial coverage")
        manifest["coverage"] = {}
        manifest["pair_comparisons"] = {}
        for key, quant in RECIPES.items():
            for cal in (False, True):
                name = f"{key}-{'cal' if cal else 'none'}"
                dest = out / f"{name}.gguf"
                args = [quantize, "--tensor-type-file", out / f"{key}-layout.txt"]
                if cal:
                    args += ["--imatrix", matrix]
                if sha(reference) != manifest["outputs"]["reference"]["sha256"]:
                    raise ValueError("reference changed during generation")
                if cal and sha(matrix) != manifest["calibration"]["matrix_sha256"]:
                    raise ValueError("calibration matrix changed during generation")
                log = command(name, args + [reference, dest, quant, THREADS], 2400)
                attest("llama-quantize", log, name)
                if cal:
                    manifest["coverage"][name] = coverage_warnings(log)
                    if manifest["coverage"][name]:
                        manifest["status"] = "partial_calibration"
                    save()
                produced = local_header(dest)
                record_header(name, produced)
                verify_output(layouts[key], produced, cal)
                describe(name, dest, produced)
            if manifest["status"] == "partial_calibration":
                raise ValueError("quantizer reports missing calibration coverage")
        for key, header in layouts.items():
            comparison = compare_payloads(header, manifest["outputs"][f"{key}-none"]["tensor_sha256"],
                                          manifest["outputs"][f"{key}-cal"]["tensor_sha256"])
            manifest["pair_comparisons"][key] = comparison
            save()
            require_payload_contrast(comparison)
        # The pinned quantizer intentionally omits embeddings/output weights from
        # its missing-coverage warning. No reported gaps is not proof that all
        # quantized weights were calibrated.
        if any(manifest["coverage"].values()):
            manifest["status"] = "partial_calibration"
            raise ValueError("quantizer reports missing calibration coverage")
        remaining_time()
        manifest["status"] = "headers_verified"
        save()
    except Exception as exc:
        if manifest["status"] != "partial_calibration":
            manifest["status"] = "failed"
        manifest["error"] = str(exc)
        save()
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="new, empty output path on local scratch disk")
    parser.add_argument("--generate", action="store_true", help="explicitly run downloads and four quantizations")
    parser.add_argument("--budget-minutes", type=int, default=105, choices=range(90, 111), metavar="90..110")
    args = parser.parse_args()
    if not args.generate:
        parser.error("pass --generate to explicitly authorize local generation; no grading")
    execute(args.directory.resolve(), args.budget_minutes)


if __name__ == "__main__":
    main()
