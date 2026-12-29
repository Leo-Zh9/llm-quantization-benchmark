"""Offline compatibility-only checks for the Granite generation and smoke entry point."""

import copy
import hashlib
import json
import os
import struct
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from qrc import controlled_coding, data, run, suites
from qrc import granite_controlled_evidence as cert, granite_controlled_smoke as ladder
from qrc import noncoding_scores as evidence, noncoding_runner as runtime

SOURCE=("a"*40,"b"*40)
SECRET="private generated response / raw tool args"


def forbidden(*args,**kwargs):
    raise AssertionError("no coding, KL, generic grading, or non-reference grading")


def pair_fixture(label):
    by_type={}
    for i,(kind,(total,eligible,ssm)) in enumerate(cert.PAIR_TYPES[label].items()):
        changed=1 if i==0 else 0
        by_type[kind]={"quantized":total,"eligible":eligible,"covered_eligible":eligible,
            "excluded_with_entry":0,"changed":changed,"changed_eligible":changed if eligible else 0,
            "ssm_eligible":ssm,"ssm_covered":ssm,"ssm_changed":0}
    return {"total_tensors":506,"changed_quantized_tensors":1,"changed_nonquantized_tensors":0,
        "eligible_quantized_tensors":208,"covered_eligible_tensors":208,"changed_eligible_tensors":1,
        "ssm_projection_tensors":72,"ssm_covered_tensors":72,"ssm_changed_tensors":0,"by_type":by_type}


def safe_receipt():
    rows=[]
    for i,role in enumerate(cert.ROLES):
        rows.append({"role":role,"artifact":{"bytes":10+i,"sha256":str(i+1)*64},
            "packed_sha256":str(i+5)*64,
            "bits_per_parameter":cert.REFERENCE_BITS if i==0 else cert.LAYOUTS[role.split("-")[0]]["bits_per_parameter"],
            "task_layers":41,"tools_count":80,"native_json":80,"structured":80,
            "reference_correct_nonzero":True if i==0 else None,"longctx_count":36 if i==0 else 0,
            "vram_layers":[41,41],"bench_full_request":True})
    return {**cert.fixed(*SOURCE),"roles":rows,"gpu":{"name":"Tesla T4","physical_count":2,"physical_index":0,
                "vram_mib":15360,"driver":"580.178.04","same_device_verified":True},
            "pairs":{k:pair_fixture(k) for k in cert.LAYOUTS},
            "calibration":{"artifact":{"bytes":10,"sha256":"c"*64},"chunks":128,"chunk_size":512,"threads":4,
            "matrix_tensor_count":832,"completion_verified":True,"no_reported_coverage_gaps":True,"layers":41,
            "logical_entries":208,"positive_count_entries":208,"logical_shape_sha256":"c"*64,
            "nonquantized_entries":0,"excluded_quantized_entries":0}}


def test_strict_receipt_and_privacy():
    doc=safe_receipt()
    assert cert.validate(cert.canonical(doc),*SOURCE)==doc
    for alter in (
        lambda x:x.update(raw=SECRET),
        lambda x:x["gpu"].update(uuid=SECRET),
        lambda x:x["roles"][0].update(native_json=0),
        lambda x:x["roles"][0].update(longctx_count=35),
        lambda x:x["roles"][1].update(task_layers=40),
        lambda x:x["roles"][2].update(bits_per_parameter=4.5),
        lambda x:x["roles"][2].update(packed_sha256=x["roles"][1]["packed_sha256"]),
        lambda x:x["roles"][2].update(raw=SECRET),
        lambda x:x["calibration"].update(no_reported_coverage_gaps=False),
        lambda x:x["calibration"].update(layers=40),
        lambda x:x["calibration"].update(matrix_tensor_count=208),
        lambda x:x["calibration"].update(logical_entries=207),
        lambda x:x["calibration"].update(positive_count_entries=207),
        lambda x:x["calibration"].update(logical_shape_sha256=SECRET),
        lambda x:x["pairs"]["k"].update(ssm_covered_tensors=71),
        lambda x:x["pairs"]["k"]["by_type"]["Q6_K"].update(eligible=23),
        lambda x:x["pairs"]["iq"]["by_type"]["IQ4_XS"].update(ssm_changed=2),
        lambda x:x["pairs"]["k"].update(changed_nonquantized_tensors=1),
        lambda x:x["pairs"]["k"].update(changed_quantized_tensors=True),
        lambda x:x["layouts"]["iq"].update(sha256=SECRET),
        lambda x:x.update(grading_allowed=True),
    ):
        # fixed() contains shared immutable-by-convention pin dictionaries.
        changed=copy.deepcopy(doc);alter(changed)
        with pytest.raises(ValueError): cert.validate(cert.canonical(changed),*SOURCE)
    with pytest.raises(ValueError):cert.validate(cert.canonical(doc)+b"\n",*SOURCE)
    with pytest.raises(ValueError):cert.validate(b'{"a":1,"a":2}',*SOURCE)


@pytest.fixture
def offline(tmp_path,monkeypatch):
    items=evidence.frozen_items()
    monkeypatch.setattr(ladder.config,"MODELS_DIR",tmp_path/"models")
    ladder.model_config()
    for owner,names in ((suites,("coding_request","coding_score","math_request","math_score",
                                "reasoning_request","reasoning_score","instruct_request","instruct_score","longctx_score")),
                        (data,("get","fetch")), (controlled_coding,("preflight","constrained_score")),
                        (run,("run_tasks","load","input_fingerprints")),
                        (ladder.llama,("kld",))):
        for name in names:monkeypatch.setattr(owner,name,forbidden)
    monkeypatch.setattr(runtime,"check_workspace",lambda p:p)
    monkeypatch.setattr(runtime,"check_source",lambda *a:None)
    monkeypatch.setattr(runtime,"check_inputs",lambda:items)
    monkeypatch.setattr(suites,"_WIKI","w"*2_000_000)
    monkeypatch.setattr(ladder.shutil,"disk_usage",lambda p:SimpleNamespace(free=cert.MIN_FREE_BYTES))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES","0")
    monkeypatch.setattr(ladder.gpu_probe,"enabled",lambda:True)
    monkeypatch.setattr(ladder.recipe,"selected_gpu",lambda:{"uuid":"local-fixture","name":"Tesla T4","physical_index":0,
        "vram_mib":15360,"driver":"580.178.04"})
    monkeypatch.setattr(ladder,"binary_paths",lambda d:{name:Path("/tmp")/name for name in cert.BINARIES})
    monkeypatch.setattr(ladder,"verify_environment",lambda *a:None)
    monkeypatch.setattr(ladder.config,"llama_build",lambda:cert.BUILD)
    pins={}
    doc=safe_receipt()
    def generate(root,gpu,paths,deadline):
        root.mkdir()
        for row,name in zip(doc["roles"],cert.FILES):
            p=row["artifact"];pins[root/name]=p["bytes"],p["sha256"]
        pins[root/cert.SOURCE_FILE]=cert.SOURCE
        pins[root/"wiki.train.raw"]=cert.TRAIN
        p=doc["calibration"]["artifact"];pins[root/"calibration.gguf"]=p["bytes"],p["sha256"]
        return {r["role"]:{k:r[k] for k in ("artifact","packed_sha256","bits_per_parameter")} for r in doc["roles"]},doc["pairs"],doc["calibration"]
    monkeypatch.setattr(ladder,"generate",generate)
    monkeypatch.setattr(ladder,"file_pin",lambda p,d:pins[p])
    servers=[]
    @contextmanager
    def server(path,log,*,ctx,parallel,extra,full_offload):
        assert (ctx,parallel,extra,full_offload)==(32768,4,["--reasoning","off","-lv","4"],True)
        servers.append(path)
        log.write_text("load_tensors: offloaded 41/41 layers to GPU\n");log.chmod(0o600)
        yield
    monkeypatch.setattr(ladder.llama,"server",server)
    (tool_name,tool_args),=items[3][0]["answer"][0].items()
    good={"name":tool_name.replace(".","_"),"arguments":{
        k:next(v for v in allowed if v!="") for k,allowed in tool_args.items() if "" not in allowed}}
    calls=[]
    def chat(messages,max_tokens,tools,kwargs):
        assert kwargs=={"enable_thinking":False}
        calls.append((max_tokens,bool(tools)))
        return {"content":SECRET,"tool_calls":[good] if tools else [],
                "prompt_tokens":None,"completion_tokens":1,"finish_reason":"tool_calls" if tools else "stop"}
    monkeypatch.setattr(ladder,"chat",chat)
    workers=[]
    def pool(fn,fixtures,n):
        workers.append(n)
        return list(map(fn,fixtures))
    monkeypatch.setattr(ladder,"run_all",pool)
    original_score=suites.tools_score
    scores=[]
    def ref_score(item,response):
        scores.append(1)
        return original_score(item,response)
    monkeypatch.setattr(suites,"tools_score",ref_score)
    def measure(path,target,ctx,extra):
        assert ctx in (8192,32768) and extra==["--reasoning","off"]
        log=target/f"vram-{ctx}.log";log.write_text("load_tensors: offloaded 41/41 layers to GPU\n");log.chmod(0o600)
        return {"fits":True,"total_mib":1300}
    monkeypatch.setattr(ladder.llama,"measure_vram",measure)
    def sub(args,**kwargs):
        if args[-1]=="--list-devices":
            return SimpleNamespace(stdout=b"CUDA0: Tesla T4 (15360 MiB)\n",stderr=b"")
        assert args[3:]==["-ngl","99","-fa","1","-p","512","-n","128","-r","3","-o","json"]
        return SimpleNamespace(stdout=b'[{"n_prompt":512,"n_gen":0,"avg_ts":10,"stddev_ts":1},'
                                      b'{"n_prompt":0,"n_gen":128,"avg_ts":5,"stddev_ts":1}]')
    monkeypatch.setattr(ladder.subprocess,"run",sub)
    return calls,workers,servers,scores,pins


def test_entry_point_fixed_compatibility_not_grading(tmp_path,offline):
    calls,workers,servers,scores,pins=offline
    p=ladder.execute(tmp_path,*SOURCE,90)
    receipt=cert.validate(p.read_bytes(),*SOURCE)
    assert len(calls)==436 and sum(t for _,t in calls)==400
    assert workers==[4,1,4,4,4,4] and len(servers)==5 and len(scores)==80
    assert [r["role"] for r in receipt["roles"]]==list(cert.ROLES)
    assert receipt["grading_allowed"] is False and receipt["coding_executed"] is False
    assert SECRET.encode() not in p.read_bytes()
    assert not list(tmp_path.rglob("*.jsonl"))
    assert not (tmp_path/"scores.zip").exists()


@pytest.mark.parametrize("mode",["storage","partial","native","malformed","wrong-count","wrong-artifact","speed"])
def test_entry_point_fail_closed(tmp_path,offline,monkeypatch,mode):
    if mode=="storage":
        monkeypatch.setattr(ladder.shutil,"disk_usage",lambda p:SimpleNamespace(free=cert.MIN_FREE_BYTES-1))
    elif mode=="partial":
        @contextmanager
        def server(path,log,**kw):
            log.write_text("load_tensors: offloaded 40/41 layers to GPU\n");log.chmod(0o600);yield
        monkeypatch.setattr(ladder.llama,"server",server)
    elif mode=="native":
        monkeypatch.setattr(ladder,"chat",lambda *a:{"content":SECRET,"tool_calls":[]})
    elif mode=="malformed":
        monkeypatch.setattr(ladder,"chat",lambda *a:{"content":"ERROR: private","tool_calls":[]})
    elif mode=="wrong-count":
        monkeypatch.setattr(ladder,"run_all",lambda fn,items,n:list(map(fn,items[:-1])))
    elif mode=="wrong-artifact":
        monkeypatch.setattr(ladder,"file_pin",lambda p,d:(1,"a"*64))
    elif mode=="speed":
        monkeypatch.setattr(ladder.llama,"measure_vram",lambda *a:{"fits":False})
    with pytest.raises(ValueError):ladder.execute(tmp_path,*SOURCE,90)
    assert not (tmp_path/"compatibility.json").exists()


def gen_header(kind,cal=False):
    return {"metadata":({ "quantize.imatrix.file":"calibration.gguf","quantize.imatrix.dataset":"wiki.train.raw",
          "quantize.imatrix.chunks_count":128,"quantize.imatrix.entries_count":1} if cal else {}),
            "bits_per_parameter":cert.REFERENCE_BITS if kind in ("BF16","F16") else cert.LAYOUTS["k" if kind=="Q4_K" else "iq"]["bits_per_parameter"],
            "parameters_by_type":{kind:256,"F32":1},"tensors":[
                {"name":"a","dims":[256],"type":kind},{"name":"b","dims":[1],"type":"F32"}]}


@pytest.mark.parametrize("mode",["good","missing-matrix","quant-warning","nonquantized","same-payload","layout","loader-count","header-count"])
def test_generation_pair_and_matrix_gates(tmp_path,monkeypatch,mode):
    root=tmp_path/"generation"
    monkeypatch.setattr(cert,"SOURCE",(3,evidence.sha(b"src")))
    monkeypatch.setattr(cert,"TRAIN",(5,evidence.sha(b"train")))
    monkeypatch.setattr(ladder,"metadata_pin",lambda *a:None)
    def dl(repo,name,**kwargs):
        p=root/name;p.write_bytes(b"src");return str(p)
    monkeypatch.setattr(ladder,"hf_hub_download",dl)
    source=gen_header("BF16");ref=gen_header("F16")
    layouts={"k":gen_header("Q4_K"),"iq":gen_header("IQ4_XS")}
    expected=copy.deepcopy(cert.LAYOUTS)
    for label in layouts:expected[label]["assignment_sha256"]=evidence.sha(ladder.recipe.assignment(layouts[label]).encode())
    monkeypatch.setattr(cert,"LAYOUTS",expected)
    def observed(root,h):
        for label,h in layouts.items():(root/(label+"-layout.txt")).write_text(ladder.recipe.assignment(h))
        return layouts
    monkeypatch.setattr(ladder,"observed_layouts",observed)
    def header(path):
        if path.name==cert.SOURCE_FILE:return source
        if path.name==cert.FILES[0]:return ref
        role=path.stem
        kind="Q4_K" if role.startswith("k-") else "IQ4_XS"
        if mode=="layout" and role=="k-cal":kind="IQ4_XS"
        h=gen_header(kind,role.endswith("-cal"))
        if mode=="header-count" and role=="k-cal":h["metadata"]["quantize.imatrix.entries_count"]=2
        return h
    monkeypatch.setattr(ladder,"header",header)
    monkeypatch.setattr(data,"get",lambda *a:b"stub")
    monkeypatch.setattr(ladder.recipe,"calibration_text",lambda path,archive:path.write_bytes(b"train"))
    paths={name:Path("/tmp")/name for name in cert.BINARIES}
    def command(tool,args,log,deadline,gpu,paths,cap):
        if tool==paths["llama-imatrix"]:
            matrix=root/"calibration.gguf";matrix.write_bytes(b"matrix")
            text="computing over 128 chunks, n_ctx=512, batch_size=512, n_seq=1\nload_tensors: offloaded 41/41 layers to GPU\n"
            if mode!="missing-matrix":text+=f"stored collected data after 128 chunks in {matrix}\n"
        elif tool==paths["llama-quantize"]:
            p=Path(args[-3]);p.write_bytes(p.name.encode());text="build 13350, commit 557d16642\n"
            if p.name.endswith("-cal.gguf"):
                n=2 if mode=="loader-count" and p.name=="k-cal.gguf" else 1
                text+=f"load_imatrix: loaded {n} importance matrix entries from {root/'calibration.gguf'} computed on 128 chunks\n"
            if mode=="quant-warning" and p.name=="k-cal.gguf":text+="1 quantizable tensors have no imatrix data:\n"
        else:raise AssertionError
        log.write_text(text);log.chmod(0o600)
        return text
    monkeypatch.setattr(ladder,"command",command)
    def matrix_header(path):
        return {"metadata":{"general.type":"imatrix","imatrix.chunk_count":128,"imatrix.chunk_size":512,
                           "imatrix.datasets":[str(root/"wiki.train.raw")]},"tensors":[{}]}
    monkeypatch.setattr(ladder.recipe,"local_header",matrix_header)
    def coverage(*args):
        return {"logical_entries":1}, {label:{kind:{"names":{"a"},"eligible":{"a"},"ssm":set(),"covered":{"a"}}}
                for label,kind in (("k","Q4_K"),("iq","IQ4_XS"))}
    monkeypatch.setattr(ladder,"matrix_coverage",coverage)
    def payload(path,h):
        a=path.name if mode!="same-payload" else path.name.replace("-cal","-none")
        b="constant" if mode!="nonquantized" else path.name
        return {"a":evidence.sha(a.encode()),"b":evidence.sha(b.encode())}
    monkeypatch.setattr(ladder.recipe,"payload_hashes",payload)
    import time
    args=(root,{},paths,time.monotonic()+10)
    if mode=="good":
        artifacts,pairs,cal=ladder.generate(*args)
        assert list(artifacts)==list(cert.ROLES)
        assert all(p["changed_quantized_tensors"]==1 and p["changed_nonquantized_tensors"]==0 for p in pairs.values())
        assert cal["completion_verified"] and cal["layers"]==41
    else:
        with pytest.raises(ValueError):ladder.generate(*args)


def dense_layouts():
    # Same model-family dense projection classes/counts, synthetic extents.
    names=[f"blk.{i}.ffn_{k}.weight" for i in range(40) for k in ("gate","up","down")]
    names += [f"blk.{i}.ssm_{k}.weight" for i in range(36) for k in ("in","out")]
    names += [f"blk.{i}.attn_{k}.weight" for i in range(36,40) for k in ("q","k","v","output")]
    assert len(names)==208
    quant=names+["token_embd.weight"]
    f32=[f"blk.{i}.norm.weight" for i in range(297)]
    # One extra dense F32 tensor tests that legitimate extras aren't forbidden
    # simply because their weights aren't quantized.
    f32dims={n:([256,32] if i==0 else [1]) for i,n in enumerate(f32)}
    k6={f"blk.{i}.ffn_down.weight" for i in range(20)}|{f"blk.{i}.attn_v.weight" for i in (36,37)}
    def make(label):
        qrows=[]
        for name in quant:
            if label=="reference":kind="F16"
            elif name=="token_embd.weight" or (label=="k" and name in k6):kind="Q6_K"
            else:kind="Q4_K" if label=="k" else "IQ4_XS"
            qrows.append({"name":name,"dims":[256,32],"type":kind})
        return {"tensors":qrows+[{"name":n,"dims":dims,"type":"F32"} for n,dims in f32dims.items()]}
    return names,make("reference"),{label:make(label) for label in ("k","iq")},f32[0]


def matrix_file(path,names,mode=None):
    # Write a genuine small GGUF v3 containing only synthetic activation
    # vectors and private count scalars. No real model/calibration data.
    def str_field(s):
        b=s.encode("ascii")
        return struct.pack("<Q",len(b))+b
    descriptors=[];payload=bytearray()
    for i,name in enumerate(names):
        for suffix,dims in (("in_sum2",[256,1]),("counts",[1,1]),("in_sum",[256,1]),("stats",[12])):
            if mode=="missing-suffix" and i==0 and suffix=="in_sum":continue
            record=name+"."+suffix
            if mode=="unknown" and i==0:record="unmapped."+suffix
            if mode=="wrong-shape" and i==0 and suffix=="in_sum2":dims=[255,1]
            while len(payload)%32:payload.extend(b"\0")
            offset=len(payload)
            size=1
            for n in dims:size*=n
            data=bytearray(size*4)
            if suffix=="counts":
                count=0.0 if mode=="zero-count" and i==0 else 1.5 if mode=="fractional-count" and i==0 else float("nan") if mode=="nonfinite-count" and i==0 else 65536.0
                data[:4]=struct.pack("<f",count)
            payload.extend(data)
            descriptors.append(str_field(record)+struct.pack("<I",len(dims))+
                               struct.pack("<"+"Q"*len(dims),*dims)+struct.pack("<IQ",0,offset))
    head=(b"GGUF"+struct.pack("<IQQ",3,len(descriptors),1)+str_field("general.type")+
          struct.pack("<I",8)+str_field("imatrix")+b"".join(descriptors))
    head+=b"\0"*((-len(head))%32)
    path.write_bytes(head+payload);path.chmod(0o600)
    return ladder.recipe.local_header(path)


def test_real_gguf_logical_coverage_and_payload_counters(tmp_path):
    names,reference,layouts,extra=dense_layouts()
    path=tmp_path/"matrix.gguf"
    header=matrix_file(path,names+[extra,"token_embd.weight"])
    logical,mapped=ladder.matrix_coverage(path,header,reference,layouts,time.monotonic()+10)
    assert logical["logical_entries"]==210 and logical["positive_count_entries"]==210
    assert logical["nonquantized_entries"]==1 and logical["excluded_quantized_entries"]==1
    assert len(logical["logical_shape_sha256"])==64
    # Digest is independent of a changed positive count payload: the full
    # matrix bytes hash changes, while logical names and shapes remain fixed.
    before=hashlib.sha256(path.read_bytes()).hexdigest()
    count=next(t for t in header["tensors"] if t["name"].endswith(".counts"))
    with path.open("r+b") as f:
        f.seek(header["header_bytes"]+count["offset"]);f.write(struct.pack("<f",32768.0))
    assert hashlib.sha256(path.read_bytes()).hexdigest()!=before
    assert ladder.matrix_coverage(path,header,reference,layouts,time.monotonic()+10)[0]==logical
    for label,layout in layouts.items():
        kind="Q4_K" if label=="k" else "IQ4_XS"
        changed={kind:["blk.0.ssm_in.weight","blk.0.ffn_gate.weight"],"Q6_K":["token_embd.weight"]}
        comparison={"changed_names_by_type":changed,
                    "total_tensors_by_type":{k:v[0] for k,v in cert.PAIR_TYPES[label].items()}|{"F32":297}}
        row=ladder.pair_record(comparison,mapped[label])
        assert row["eligible_quantized_tensors"]==row["covered_eligible_tensors"]==208
        assert row["ssm_projection_tensors"]==row["ssm_covered_tensors"]==72
        assert row["changed_quantized_tensors"]==3 and row["changed_eligible_tensors"]==2 and row["ssm_changed_tensors"]==1
        assert row["by_type"]["Q6_K"]["excluded_with_entry"]==1


@pytest.mark.parametrize("mode",["missing-entry","missing-suffix","unknown","wrong-shape","zero-count",
                                   "fractional-count","nonfinite-count","duplicate-record"])
def test_matrix_missing_ambiguous_or_wrong_shape_fails(tmp_path,mode):
    names,reference,layouts,_=dense_layouts()
    path=tmp_path/"matrix.gguf"
    if mode=="missing-entry":names=names[1:]
    elif mode=="duplicate-record":names=names+[names[0]]
    header=matrix_file(path,names,mode)
    with pytest.raises(ValueError):ladder.matrix_coverage(path,header,reference,layouts,time.monotonic()+10)
