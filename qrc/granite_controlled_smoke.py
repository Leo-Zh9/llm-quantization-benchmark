"""Generate Granite K/IQ calibration pairs and check compatibility, never grade."""

import argparse
import hashlib
import io
import json
import math
import os
import re
import shutil
import socket
import stat
import struct
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

from huggingface_hub import get_hf_file_metadata, hf_hub_download, hf_hub_url

from . import config, controlled_recipe as recipe, data, gguf_metadata, gpu_probe, llama
from . import granite_controlled_evidence as cert
from . import noncoding_runner as runtime, noncoding_scores as evidence, suites
from .client import chat, run_all
from .controlled_smoke import offload_evidence

require = cert.require
SERVER_ARGS = ["--reasoning", "off"]
TEMPLATE_KWARGS = {"enable_thinking": False}


# Diagnostic only. The fixed enum never includes a path, exception or response.
FAILURE_STAGES = ('WORKER_BOUND', 'WORKSPACE', 'SOURCE', 'RUNTIME', 'MODEL_CONFIG', 'FROZEN_INPUT', 'DEVICE_IDENTITY', 'BINARY_IDENTITY', 'SOURCE_METADATA', 'SOURCE_DOWNLOAD', 'SOURCE_HASH', 'SOURCE_HEADER', 'LAYOUT_METADATA', 'LAYOUT_HEADER', 'LAYOUT_DESCRIPTOR', 'REFERENCE_CONVERSION', 'REFERENCE_HEADER', 'REFERENCE_PAYLOAD', 'CALIBRATION_TRAIN', 'IMATRIX_EXECUTION', 'IMATRIX_HEADER', 'IMATRIX_COMPLETION', 'IMATRIX_OFFLOAD', 'MATRIX_COVERAGE', 'K_NONE_GENERATION', 'K_CAL_GENERATION', 'IQ_NONE_GENERATION', 'IQ_CAL_GENERATION', 'GENERATED_HEADER', 'CALIBRATED_LOG', 'GENERATED_PAYLOAD', 'PAIR_CONTRAST', 'GENERATION_FINAL_VERIFY', 'TASK_SERVER_STARTUP', 'TASK_OFFLOAD', 'NATIVE_TOOL_RESPONSE', 'NATIVE_TOOL_GATE', 'LONG_CONTEXT_RESPONSE', 'TASK_SERVER_CLOSE', 'VRAM_PROBE', 'VRAM_OFFLOAD', 'BENCHMARK', 'FINAL_VERIFY', 'RECEIPT')
FAILURE_FILE = "compatibility-failure.enum"
failure_stage = "WORKER_BOUND"


def mark(stage):
    global failure_stage
    require(stage in FAILURE_STAGES, "invalid diagnostic stage")
    failure_stage = stage


def write_failure(workspace):
    if (failure_stage not in FAILURE_STAGES or not workspace.is_absolute()
            or workspace.parent != Path("/tmp") or not workspace.name.startswith("granite-compat-")):
        return
    fd = os.open(workspace, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        info = os.fstat(fd)
        if info.st_uid != os.getuid() or info.st_mode & 0o077:
            return
        with os.fdopen(os.open(FAILURE_FILE, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                              0o600, dir_fd=fd), "wb") as f:
            f.write((failure_stage + "\n").encode("ascii"))
    finally:
        os.close(fd)


def file_pin(path, deadline):
    require(path.is_absolute() and path.resolve(strict=True) == path, "artifact path differs")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    try:
        info = os.fstat(fd)
        identity = evidence.identity(info)
        require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_size > 0, "not regular artifact")
        h = hashlib.sha256()
        with os.fdopen(os.dup(fd), "rb") as f:
            while True:
                runtime.deadline_check(deadline)
                chunk = f.read(8 * 1024**2)
                if not chunk:
                    break
                h.update(chunk)
        require(evidence.unchanged(info, os.fstat(fd)) and evidence.unchanged(info, path.stat(follow_symlinks=False))
                and evidence.identity(os.fstat(fd)) == identity, "artifact changed while hashing")
        return info.st_size, h.hexdigest()
    finally:
        os.close(fd)


def model_config():
    p = config.MODEL_CONFIGS / (cert.MODEL + ".yaml")
    require(p.resolve(strict=True) == p and p.is_file(), "model config differs")
    m = config.load_model(str(p))
    require((m.slug,m.repo,m.revision,m.license,m.reference) ==
            (cert.MODEL,cert.REPO,cert.REVISION,cert.LICENSE,"BF16")
            and m.quants["BF16"] == cert.SOURCE_FILE
            and m.quants["Q4_K_M"] == cert.SOURCE_FILE.replace("BF16","Q4_K_M")
            and m.server_args == [] and m.chat_template_kwargs == {}
            and not config.MODELS_DIR.exists() and not config.MODELS_DIR.is_symlink(),
            "historical model config differs")
    # Historical runs did not pass explicit nonthinking options. This smoke
    # prospectively tests the native template under the controlled settings.
    return m


def check_header(h):
    meta = h["metadata"]
    template = meta.get("tokenizer.chat_template")
    require(meta.get("general.architecture") == "granitehybrid"
            and meta.get("granitehybrid.block_count") == cert.BLOCKS
            and meta.get("granitehybrid.context_length") == cert.CONTEXT
            and h["parameters"] == cert.PARAMETERS and len(h["tensors"]) == cert.TENSORS
            and isinstance(template,str) and evidence.sha(template.encode()) == cert.TEMPLATE_SHA,
            "native template or checkpoint header differs")


def header(path):
    h = recipe.local_header(path, model_metadata=True)
    check_header(h)
    return h


def metadata_pin(name, expected):
    meta = get_hf_file_metadata(hf_hub_url(cert.REPO,name,revision=cert.REVISION),token=False)
    require((meta.commit_hash,meta.size,meta.etag) == (cert.REVISION,*expected), "remote LFS pin differs")


def observed_layouts(root, source_header):
    layouts = {}
    for label,pin in cert.LAYOUTS.items():
        variant = pin["variant"]
        name = cert.SOURCE_FILE.replace("BF16",variant)
        mark("LAYOUT_METADATA")
        metadata_pin(name,(pin["bytes"],pin["sha256"]))
        proxy = SimpleNamespace(repo=cert.REPO,revision=cert.REVISION,quants={variant:name})
        mark("LAYOUT_HEADER")
        h = gguf_metadata.fetch_header(proxy,variant,model_metadata=True)
        check_header(h)
        recipe.require_shapes(source_header,h)
        require(h["file_bytes"] == pin["bytes"] and h["bits_per_parameter"] == pin["bits_per_parameter"],
                "publisher layout differs")
        mark("LAYOUT_DESCRIPTOR")
        # Match historical header projection for assignment/descriptor
        # evidence, while separately pinning the native template/context.
        projection = {**h,"metadata":{k:v for k,v in h["metadata"].items()
                     if k != "tokenizer.chat_template" and not k.endswith(".context_length")}}
        descriptor = (json.dumps(projection,indent=2)+"\n").encode()
        assignment = recipe.assignment(h).encode()
        require(evidence.sha(descriptor)==pin["observed_sha256"]
                and evidence.sha(assignment)==pin["assignment_sha256"], "exact descriptor/assignment differs")
        runtime.write_private(root/(label+"-observed.json"),descriptor)
        runtime.write_private(root/(label+"-layout.txt"),assignment)
        layouts[label]=h
    return layouts


def binary_paths(deadline):
    directory = config.LLAMA_DIR
    require(directory.is_dir() and directory.resolve(strict=True)==directory,"binary directory differs")
    paths = {}
    for name,digest in cert.BINARIES.items():
        path = Path(config.exe(name))
        require(path.parent == directory and os.access(path,os.X_OK) and file_pin(path,deadline)[1]==digest,
                "compatible executable differs")
        paths[name] = path
    return paths


def verify_environment(gpu, paths, deadline):
    require(os.environ.get("CUDA_VISIBLE_DEVICES")==gpu["uuid"] and not llama.CPU and gpu_probe.enabled()
            and gpu_probe.actual_selected()==[gpu["uuid"],gpu["pci_bus_id"],"Tesla T4",str(gpu["vram_mib"]),gpu["driver"]],
            "GPU identity changed")
    require(binary_paths(deadline)==paths,"runtime binary path differs")


def command(path, args, log, deadline, gpu, paths, cap):
    verify_environment(gpu,paths,deadline)
    require(path in paths.values(),"unknown executable")
    timeout=min(cap,int(deadline-time.monotonic()))
    require(timeout>0,"command deadline")
    with os.fdopen(os.open(log,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600),"wb") as file:
        subprocess.run([str(path),*map(str,args)],check=True,stdout=file,stderr=subprocess.STDOUT,timeout=timeout)
    raw=evidence.strict_read(log,log.parent,32*1024**2).decode("utf-8",errors="replace")
    recipe.require_build(raw)
    verify_environment(gpu,paths,deadline)
    return raw


def attest(log):
    text=evidence.strict_read(log,log.parent,32*1024**2).decode("utf-8",errors="replace")
    marker=offload_evidence(text)
    require(marker=={"status":"full","offloaded":cert.LAYERS,"total":cert.LAYERS},
            "full GPU placement not observed")
    return cert.LAYERS


def matrix_coverage(path, matrix_header, reference, layouts, deadline):
    """Read only dense logical entry descriptors and one private count each.

    Fresh b13350 save_imatrix writes F32 .in_sum2/.counts/.in_sum/.stats
    records; the loader strips these exact suffixes. No prune/remapping or
    include/exclude filters are used. Granite's known dense matmul projections
    have one count and an activation vector of the weight's input width.
    """
    require(set(layouts)==set(cert.PAIR_TYPES),"controlled layouts differ")
    tensors=recipe.tensor_map(reference)
    require(len(tensors)==cert.TENSORS,"reference tensor count differs")
    suffixes=("in_sum2","counts","in_sum","stats")
    groups={}
    for row in matrix_header["tensors"]:
        match=re.fullmatch(r"([a-z0-9_.]+)\.(in_sum2|counts|in_sum|stats)",row["name"])
        require(match is not None,"unrecognized matrix record")
        name,suffix=match.groups()
        require(name in tensors and row["type"]=="F32","unmapped or non-F32 matrix entry")
        group=groups.setdefault(name,{})
        require(suffix not in group,"duplicate matrix record")
        group[suffix]=row
    require(cert.ELIGIBLE<=len(groups)<=cert.TENSORS,"logical matrix count differs")
    require(len(matrix_header["tensors"])==4*len(groups),"matrix group count differs")
    before=file_pin(path,deadline)
    require(before[0]==matrix_header["file_bytes"],"matrix file/header size differs")
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK|os.O_CLOEXEC)
    logical=[]
    try:
        info=os.fstat(fd)
        require(stat.S_ISREG(info.st_mode) and info.st_nlink==1 and info.st_size==before[0],"matrix file differs")
        for name,group in sorted(groups.items()):
            runtime.deadline_check(deadline)
            require(set(group)==set(suffixes),"incomplete logical matrix group")
            dims,_=tensors[name]
            require(dims[1]>1 and dims[2:]==(1,1),"matrix entry not a known dense weight")
            expected={"in_sum2":(dims[0],1,1,1),"in_sum":(dims[0],1,1,1),
                      "counts":(1,1,1,1),"stats":(12,1,1,1)}
            shapes={k:recipe.canonical_shape(v["dims"]) for k,v in group.items()}
            require(shapes==expected,"matrix entry shape differs from dense input width")
            count=group["counts"]
            require(count["params"]==1 and type(count["offset"]) is int,"invalid matrix count descriptor")
            offset=matrix_header["header_bytes"]+count["offset"]
            require(matrix_header["header_bytes"]<=offset<=info.st_size-4,"matrix count range differs")
            raw=os.pread(fd,4,offset)
            require(len(raw)==4,"truncated matrix count")
            value=struct.unpack("<f",raw)[0]
            require(math.isfinite(value) and 0<value<=2**24 and value.is_integer(),"matrix count not positive integral")
            logical.append([name,list(dims),[[suffix,list(shapes[suffix])] for suffix in suffixes]])
        require(evidence.unchanged(info,os.fstat(fd)) and
                evidence.unchanged(info,path.stat(follow_symlinks=False)),"matrix changed while reading counts")
    finally:
        os.close(fd)
    require(file_pin(path,deadline)==before,"matrix changed during coverage audit")
    mapped=set(groups)
    coverage={}
    common_eligible=None
    common_quantized=None
    for label,h in layouts.items():
        layout=recipe.tensor_map(h)
        by_type={}
        quantized={name for name,(_,kind) in layout.items() if kind not in ("F32","F16","BF16")}
        excluded={"token_embd.weight"}
        require(excluded<=quantized and len(quantized)==209,"quantized head/layout differs")
        eligible=quantized-excluded
        require(len(eligible)==cert.ELIGIBLE and eligible<=mapped,"missing eligible dense matrix entry")
        ssm={name for name in eligible if re.fullmatch(r"blk\.\d+\.ssm_(in|out)\.weight",name)}
        for name in eligible:
            match=re.fullmatch(r"blk\.(\d+)\.(ffn_(?:gate|up|down)|ssm_(?:in|out)|attn_(?:q|k|v|output))\.weight",name)
            require(match is not None and int(match[1])<cert.BLOCKS
                    and layout[name][0][1]>1 and layout[name][0][2:]==(1,1),"unexpected eligible class")
        require(len(ssm)==cert.SSM_PROJECTIONS,"SSM projection count differs")
        require(sum(name.endswith(".ssm_in.weight") for name in ssm)==36
                and sum(name.endswith(".ssm_out.weight") for name in ssm)==36,"SSM projections differ")
        if common_eligible is None:
            common_eligible,common_quantized=eligible,quantized
        require(eligible==common_eligible and quantized==common_quantized,"pair eligibility differs")
        for kind,(total,expected_eligible,expected_ssm) in cert.PAIR_TYPES[label].items():
            names={name for name in quantized if layout[name][1]==kind}
            active=names&eligible
            recurrent=names&ssm
            require((len(names),len(active),len(recurrent))==(total,expected_eligible,expected_ssm)
                    and active<=mapped,"per-type matrix coverage differs")
            by_type[kind]={"names":names,"eligible":active,"ssm":recurrent,"covered":names&mapped}
        require(set().union(*(v["names"] for v in by_type.values()))==quantized,"unrecognized quantized type")
        coverage[label]=by_type
    nonquantized=mapped-common_quantized
    excluded=mapped&(common_quantized-common_eligible)
    require(len(mapped)==cert.ELIGIBLE+len(nonquantized)+len(excluded),"matrix coverage accounting differs")
    # Digest only names and normalized descriptor shapes, never activations,
    # counts, path metadata or token arrays. Extra observed F32 entries do
    # not enter the eligible coverage denominator.
    return {"logical_entries":len(mapped),"positive_count_entries":len(mapped),
            "logical_shape_sha256":evidence.sha(cert.canonical(logical)),
            "nonquantized_entries":len(nonquantized),"excluded_quantized_entries":len(excluded)},coverage


def pair_record(comparison,coverage):
    changed=comparison["changed_names_by_type"]
    require(set(changed)<=set(coverage)|{"F32","F16","BF16"},"unexpected changed tensor type")
    by_type={}
    for kind,group in coverage.items():
        names,eligible,ssm,covered=(group[k] for k in ("names","eligible","ssm","covered"))
        delta=set(changed.get(kind,[]))
        require(delta<=names,"changed payload outside layout")
        by_type[kind]={"quantized":len(names),"eligible":len(eligible),
                      "covered_eligible":len(covered&eligible),"excluded_with_entry":len(covered-eligible),
                      "changed":len(delta),"changed_eligible":len(delta&eligible),
                      "ssm_eligible":len(ssm),"ssm_covered":len(ssm&covered),"ssm_changed":len(delta&ssm)}
    nonquantized=sum(len(changed.get(k,[])) for k in ("F32","F16","BF16"))
    totals={"changed":"changed_quantized_tensors","eligible":"eligible_quantized_tensors",
            "covered_eligible":"covered_eligible_tensors","changed_eligible":"changed_eligible_tensors",
            "ssm_eligible":"ssm_projection_tensors","ssm_covered":"ssm_covered_tensors",
            "ssm_changed":"ssm_changed_tensors"}
    return {"total_tensors":sum(comparison["total_tensors_by_type"].values()),
            "changed_nonquantized_tensors":nonquantized,"by_type":by_type,
            **{name:sum(v[key] for v in by_type.values()) for key,name in totals.items()}}


def generate(root,gpu,paths,deadline):
    # A fresh directory is required, with no artifact reuse.
    root.mkdir(mode=0o700,exist_ok=False)
    source=root/cert.SOURCE_FILE
    mark("SOURCE_METADATA")
    metadata_pin(cert.SOURCE_FILE,cert.SOURCE)
    mark("SOURCE_DOWNLOAD")
    downloaded=Path(hf_hub_download(cert.REPO,cert.SOURCE_FILE,revision=cert.REVISION,
                    local_dir=root,token=False,force_download=True))
    mark("SOURCE_HASH")
    require(downloaded==source and file_pin(source,deadline)==cert.SOURCE,"pinned BF16 source differs")
    mark("SOURCE_HEADER")
    source_header=header(source)
    require(set(source_header["parameters_by_type"])<={"BF16","F32"}
            and not any(k.startswith("quantize.imatrix.") for k in source_header["metadata"]),
            "source precision/calibration differs")
    layouts=observed_layouts(root,source_header)
    reference=root/cert.FILES[0]
    quantize=paths["llama-quantize"]
    mark("REFERENCE_CONVERSION")
    command(quantize,[source,reference,"F16",cert.THREADS],root/"reference.log",deadline,gpu,paths,1200)
    mark("REFERENCE_HEADER")
    ref_header=header(reference)
    recipe.require_shapes(source_header,ref_header)
    require(set(ref_header["parameters_by_type"])<={"F16","F32"}
            and ref_header["bits_per_parameter"]==cert.REFERENCE_BITS,
            "derived F16 layout differs")
    source_pin=file_pin(source,deadline)
    require(source_pin==cert.SOURCE,"source changed during conversion")
    artifacts={}
    payloads={}
    def describe(role,path,h):
        p1=file_pin(path,deadline)
        hashed=recipe.payload_hashes(path,h)
        require(file_pin(path,deadline)==p1,"artifact changed during packed hashing")
        artifacts[role]={"artifact":cert.pin(p1),"packed_sha256":recipe.packed_sha(hashed),
                         "bits_per_parameter":h["bits_per_parameter"]}
        payloads[role]=hashed
    mark("REFERENCE_PAYLOAD")
    describe("reference",reference,ref_header)
    ref_pin=artifacts["reference"]["artifact"]
    mark("CALIBRATION_TRAIN")
    train=root/"wiki.train.raw"
    recipe.calibration_text(train,io.BytesIO(data.get(data.SOURCES["wikitext"])))
    require(file_pin(train,deadline)==cert.TRAIN,"calibration train bytes differ")
    matrix=root/"calibration.gguf"
    imatrix=paths["llama-imatrix"]
    args=recipe.imatrix_args(imatrix,reference,train,matrix)[1:]
    mark("IMATRIX_EXECUTION")
    log=command(imatrix,args,root/"imatrix.log",deadline,gpu,paths,2400)
    mark("IMATRIX_HEADER")
    matrix_header=recipe.local_header(matrix)
    mark("IMATRIX_COMPLETION")
    cal,complete=recipe.verify_matrix(matrix_header,log,matrix)
    require(complete and not cal["coverage_warnings"] and cal["recorded_chunks"]==cert.CHUNKS
            and cal["recorded_chunk_size"]==cert.CHUNK_SIZE,"matrix completion/coverage differs")
    mark("IMATRIX_OFFLOAD")
    layers=attest(root/"imatrix.log")
    matrix_pin=file_pin(matrix,deadline)
    mark("MATRIX_COVERAGE")
    logical,coverage=matrix_coverage(matrix,matrix_header,ref_header,layouts,deadline)
    for role,name in zip(cert.ROLES[1:],cert.FILES[1:]):
        label,mode=role.split("-")
        calibrated=mode=="cal"
        args=["--tensor-type-file",root/(label+"-layout.txt")]
        layout=cert.LAYOUTS[label]
        require(file_pin(root/(label+"-layout.txt"),deadline)[1]==layout["assignment_sha256"],
                "layout changed before generation")
        if calibrated:
            require(file_pin(matrix,deadline)==matrix_pin,"matrix changed")
            args += ["--imatrix",matrix]
        require(cert.pin(file_pin(reference,deadline))==ref_pin,"reference changed")
        path=root/name
        mark({"k-none":"K_NONE_GENERATION","k-cal":"K_CAL_GENERATION","iq-none":"IQ_NONE_GENERATION","iq-cal":"IQ_CAL_GENERATION"}[role])
        log=command(quantize,args+[reference,path,layout["variant"],cert.THREADS],
                    root/(role+".log"),deadline,gpu,paths,2400)
        mark("GENERATED_HEADER")
        h=header(path)
        recipe.verify_output(layouts[label],h,calibrated)
        if calibrated:
            mark("CALIBRATED_LOG")
            require(not recipe.coverage_warnings(log),"reported calibration coverage gaps")
            loaded=re.findall(r"(?m)^load_imatrix: loaded (\d+) importance matrix entries from (.+) computed on (\d+) chunks$",log)
            require(loaded==[(str(logical["logical_entries"]),str(matrix),str(cert.CHUNKS))]
                    and h["metadata"]["quantize.imatrix.entries_count"]==logical["logical_entries"],
                    "quantizer logical entry count differs")
        mark("GENERATED_PAYLOAD")
        describe(role,path,h)
    mark("PAIR_CONTRAST")
    pair_counts={}
    for label,h in layouts.items():
        comparison=recipe.compare_payloads(h,payloads[label+"-none"],payloads[label+"-cal"])
        recipe.require_payload_contrast(comparison)
        pair_counts[label]=pair_record(comparison,coverage[label])
    mark("GENERATION_FINAL_VERIFY")
    require(file_pin(source,deadline)==cert.SOURCE and file_pin(train,deadline)==cert.TRAIN
            and file_pin(matrix,deadline)==matrix_pin,"generation source/train/matrix changed")
    return artifacts,pair_counts,{"artifact":cert.pin(matrix_pin),"chunks":cal["recorded_chunks"],
        "chunk_size":cal["recorded_chunk_size"],"threads":cert.THREADS,
        "matrix_tensor_count":cal["matrix_tensor_count"],"completion_verified":True,
        "no_reported_coverage_gaps":True,"layers":layers,**logical}


def compatibility(role,path,root,items,deadline):
    root.mkdir(mode=0o700,exist_ok=False)
    log=root/"server.log"
    with socket.socket(socket.AF_INET,socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        probe.bind(("127.0.0.1",llama.PORT))
    mark("TASK_SERVER_STARTUP")
    with llama.server(path,log,ctx=32768,parallel=4,full_offload=True,
                      extra=[*SERVER_ARGS,"-lv","4"]):
        mark("TASK_OFFLOAD")
        layers=attest(log)
        def dispatch(suite,fixtures,make):
            def one(item):
                runtime.deadline_check(deadline)
                req=make(item)
                resp=chat(req["messages"],req["max_tokens"],req.get("tools"),TEMPLATE_KWARGS)
                require(type(resp["content"]) is str and not resp["content"].startswith("ERROR:"),
                        "compatibility response failed")
                row={"id":evidence.item_id(item),"tool_calls":resp["tool_calls"],
                     "prompt_tokens":resp.get("prompt_tokens"),"completion_tokens":resp.get("completion_tokens"),
                     "finish":resp.get("finish_reason")}
                evidence.normalized_row(row)
                if role=="reference" and suite=="tools":
                    row["correct"]=suites.tools_score(item,resp)
                    require(type(row["correct"]) is bool,"reference tool gate invalid")
                return row
            rows=run_all(one,fixtures,1 if suite=="longctx" else 4)
            require([r["id"] for r in rows]==[evidence.item_id(i) for i in fixtures],
                    "compatibility count/order differs")
            runtime.deadline_check(deadline)
            return rows
        mark("NATIVE_TOOL_RESPONSE")
        tools=dispatch("tools",items[3],suites.tools_request)
        mark("NATIVE_TOOL_GATE")
        native=evidence.native_json(tools)
        structured=sum(bool(r["tool_calls"]) for r in tools)
        match=any(r["correct"] for r in tools) if role=="reference" else None
        if role=="reference":
            require(native>0 and match is True,"reference native tool compatibility absent")
            mark("LONG_CONTEXT_RESPONSE")
            longctx=len(dispatch("longctx",items[2],suites.longctx_request))
        else:
            longctx=0
        mark("TASK_SERVER_CLOSE")
    return {"task_layers":layers,"tools_count":len(tools),"native_json":native,"structured":structured,
            "reference_correct_nonzero":match,"longctx_count":longctx}


def speed(path,root,gpu,paths,deadline):
    layers=[]
    for ctx in (8192,32768):
        verify_environment(gpu,paths,deadline)
        mark("VRAM_PROBE")
        value=llama.measure_vram(path,root,ctx,SERVER_ARGS)
        require(value["fits"] is True and evidence.number(value["total_mib"],1,gpu["vram_mib"]),
                "VRAM compatibility failed")
        mark("VRAM_OFFLOAD")
        layers.append(attest(root/f"vram-{ctx}.log"))
    verify_environment(gpu,paths,deadline)
    timeout=min(600,int(deadline-time.monotonic()))
    require(timeout>0,"bench deadline")
    mark("BENCHMARK")
    result=subprocess.run([str(paths["llama-bench"]),"-m",str(path),"-ngl","99","-fa","1",
                          "-p","512","-n","128","-r","3","-o","json"],
                          check=True,capture_output=True,timeout=timeout)
    rows=evidence.strict_json(result.stdout.decode("utf-8"))
    require(type(rows) is list and len(rows)==2
            and {(r["n_prompt"],r["n_gen"]) for r in rows}=={(512,0),(0,128)}
            and all(evidence.number(r["avg_ts"],1e-12,1e7) for r in rows),"benchmark compatibility differs")
    return {"vram_layers":layers,"bench_full_request":True}


def execute(workspace,commit,tree,minutes):
    require(cert.integer(minutes,90,105),"invalid smoke budget")
    deadline=time.monotonic()+minutes*60
    mark("WORKSPACE")
    workspace=runtime.check_workspace(workspace)
    require(shutil.disk_usage(workspace).free>=cert.MIN_FREE_BYTES,"insufficient private storage")
    mark("SOURCE")
    runtime.check_source(commit,tree)
    mark("RUNTIME")
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="0" and gpu_probe.enabled()
            and runtime.TASK_CTX==32768 and runtime.TASK_SLOTS==4 and runtime.VRAM_CTX==(8192,32768)
            and (recipe.CHUNKS,recipe.CONTEXT,recipe.THREADS)==(cert.CHUNKS,cert.CHUNK_SIZE,cert.THREADS)
            and (recipe.TRAIN_BYTES,recipe.TRAIN_SHA)==cert.TRAIN,"runtime protocol differs")
    mark("MODEL_CONFIG")
    model_config()
    mark("FROZEN_INPUT")
    items=runtime.check_inputs()
    mark("DEVICE_IDENTITY")
    gpu=recipe.selected_gpu()
    require(gpu["name"]=="Tesla T4" and gpu["physical_index"]==0
            and cert.integer(gpu["vram_mib"],14000,16384),"unexpected GPU")
    mark("BINARY_IDENTITY")
    paths=binary_paths(deadline)
    verify_environment(gpu,paths,deadline)
    require(config.llama_build()==cert.BUILD,"server build differs")
    check=subprocess.run([str(paths["llama-server"]),"--list-devices"],check=True,capture_output=True,timeout=30)
    rows=re.findall(r"^\s*CUDA\d+:.*$",(check.stdout+check.stderr).decode("utf-8",errors="replace"),re.M)
    require(len(rows)==1 and re.fullmatch(r"\s*CUDA0: Tesla T4 \([^\r\n]+\)\s*", rows[0]),"unexpected CUDA device")
    root=workspace/"generation"
    artifacts,pairs,cal=generate(root,gpu,paths,deadline)
    records=[]
    for role,name in zip(cert.ROLES,cert.FILES):
        verify_environment(gpu,paths,deadline)
        path=root/name
        row={"role":role,**artifacts[role]}
        require(cert.pin(file_pin(path,deadline))==row["artifact"],"artifact changed before task")
        target=workspace/("smoke-"+role)
        row.update(compatibility(role,path,target,items,deadline))
        require(cert.pin(file_pin(path,deadline))==row["artifact"],"artifact changed after task")
        row.update(speed(path,target,gpu,paths,deadline))
        require(cert.pin(file_pin(path,deadline))==row["artifact"],"artifact changed after speed")
        records.append(row)
    runtime.check_source(commit,tree)
    mark("FINAL_VERIFY")
    require(runtime.check_inputs()==items,"frozen input changed")
    verify_environment(gpu,paths,deadline)
    for row,name in zip(records,cert.FILES):
        require(cert.pin(file_pin(root/name,deadline))==row["artifact"],"final model artifact changed")
    require(file_pin(root/cert.SOURCE_FILE,deadline)==cert.SOURCE and file_pin(root/"wiki.train.raw",deadline)==cert.TRAIN
            and cert.pin(file_pin(root/"calibration.gguf",deadline))==cal["artifact"],"final source/train/matrix changed")
    mark("RECEIPT")
    doc={**cert.fixed(commit,tree),"gpu":{"name":"Tesla T4","physical_count":2,"physical_index":0,
        "vram_mib":gpu["vram_mib"],"driver":gpu["driver"],"same_device_verified":True},
        "calibration":cal,"pairs":pairs,"roles":records}
    raw=cert.canonical(doc)
    cert.validate(raw,commit,tree)
    runtime.deadline_check(deadline)
    destination=workspace/"compatibility.json"
    runtime.write_private(destination,raw)
    require(evidence.strict_read(destination,workspace,cert.MAX_RECEIPT)==raw,"private receipt changed")
    return destination


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("workspace",type=Path)
    p.add_argument("--source-commit",required=True)
    p.add_argument("--source-tree",required=True)
    p.add_argument("--budget-minutes",required=True,type=int)
    p.add_argument("--generate-and-smoke",action="store_true")
    a=p.parse_args()
    if not a.generate_and_smoke:
        p.error("explicit compatibility-only gate required")
    try:
        mark("WORKER_BOUND")
        require(os.getsid(0)==os.getpid(),"externally bounded process group required")
        execute(a.workspace,a.source_commit,a.source_tree,a.budget_minutes)
    except BaseException:
        try:
            write_failure(a.workspace)
        except BaseException:
            pass
        raise SystemExit(1) from None
    print("Granite controlled compatibility receipt derived privately; no grading",flush=True)


if __name__=="__main__":
    main()
