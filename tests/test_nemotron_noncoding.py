"""Offline entry-point tests; no GPU, model downloads, or generated code."""

import copy
import os
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from qrc import data, noncoding_scores as e, noncoding_runner as runtime
from qrc import controlled_coding, nemotron_noncoding as ladder, suites, run

SOURCE = ("a" * 40, "b" * 40)
SECRET = "private response synthetic tool args"


def forbidden(*args, **kwargs):
    raise AssertionError("coding or KL must not execute")


@pytest.fixture
def offline(tmp_path, monkeypatch):
    items = e.frozen_items()
    monkeypatch.setattr(ladder.config, "MODELS_DIR", tmp_path / "models")
    model = ladder.get_model()
    for owner,names in ((suites,("coding_request","coding_score")),
                        (data,("get","fetch")),
                        (controlled_coding,("preflight","constrained_score")),
                        (run,("run_tasks","load","input_fingerprints")),
                        (ladder.llama,("kld",))):
        for name in names:
            monkeypatch.setattr(owner,name,forbidden)
    monkeypatch.setattr(runtime,"check_workspace",lambda p:p)
    monkeypatch.setattr(runtime,"check_source",lambda *a:None)
    monkeypatch.setattr(runtime,"check_inputs",lambda:items)
    monkeypatch.setattr(suites,"_WIKI","w"*2_000_000)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES","0")
    monkeypatch.setattr(ladder.gpu_probe,"enabled",lambda:True)
    prior=tmp_path/"prior.json"
    raw=e.canonical(ladder.expected_compatibility())
    assert (len(raw),e.sha(raw))==e.COMPATIBILITY[e.NEMOTRON]
    prior.write_bytes(raw); prior.chmod(0o600)
    monkeypatch.setattr(ladder.shutil,"disk_usage",lambda p:SimpleNamespace(free=40*1024**3))
    monkeypatch.setattr(ladder.recipe,"selected_gpu",lambda:{"name":"Tesla T4","physical_index":0,
        "vram_mib":15360,"driver":"580.178.04"})
    monkeypatch.setattr(ladder,"binaries",lambda:dict(e.NEMOTRON_BINARIES))
    monkeypatch.setattr(ladder,"same_hardware",lambda *a:None)
    downloads=[]
    files={}
    def download(m,role,header):
        downloads.append(role)
        assert m.quants==model.quants and (header is None)==(role=="BF16")
        src=ladder.PINS[role]
        local=e.NEMOTRON_REFERENCE if role=="BF16" else src
        files[m.path(role)]=local
        return {},src,local
    monkeypatch.setattr(ladder,"download",download)
    monkeypatch.setattr(ladder,"file_pin",lambda path:files[path])
    servers=[]
    @contextmanager
    def server(path,log,*,ctx,parallel,extra,full_offload):
        assert (ctx,parallel,extra,full_offload)==(32768,4,["--reasoning","off","-lv","4"],False)
        servers.append(path)
        log.write_text("load_tensors: offloaded 43/43 layers to GPU\n")
        log.chmod(0o600)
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
    monkeypatch.setattr(runtime,"chat",chat)
    workers=[]
    def pool(fn,fixtures,n):
        workers.append(n)
        return list(map(fn,fixtures))
    monkeypatch.setattr(runtime,"run_all",pool)
    def measure(path,target,ctx,extra):
        assert ctx in (8192,32768) and extra==["--reasoning","off"]
        log=target/f"vram-{ctx}.log"
        log.write_text("load_tensors: offloaded 43/43 layers to GPU\n")
        log.chmod(0o600)
        return {"fits":True,"total_mib":1300}
    monkeypatch.setattr(ladder.llama,"measure_vram",measure)
    def bench(args,**kwargs):
        assert args[3:]==["-ngl","99","-fa","1","-p","512","-n","128","-r","3","-o","json"]
        assert kwargs=={"check":True,"capture_output":True,"timeout":600}
        return SimpleNamespace(stdout=b'[{"n_prompt":512,"n_gen":0,"avg_ts":10,"stddev_ts":1},'
                                      b'{"n_prompt":0,"n_gen":128,"avg_ts":5,"stddev_ts":1}]',stderr=b"bad metadata \xc4...")
    monkeypatch.setattr(ladder.subprocess,"run",bench)
    return prior,downloads,servers,calls,workers


def test_frozen_entry_point_regrades_1744_items(offline,tmp_path):
    prior,downloads,servers,calls,workers=offline
    path=ladder.execute(tmp_path,prior,*SOURCE)
    summary=e.verify_archive(path.read_bytes(),e.NEMOTRON,*SOURCE)
    assert path==tmp_path/"scores.zip"
    assert summary["total_requests"]==len(calls)==1744
    assert summary["model_license"]==e.NEMOTRON_LICENSE
    assert summary["kl_chunks"] is None and summary["kl_full_offload_attested"] is None
    assert sum(t for _,t in calls)==320 and len(servers)==4
    assert workers==[4,4,1,4,4]*4 and downloads==list(e.ROLES[e.NEMOTRON])
    assert SECRET.encode() not in path.read_bytes()
    assert len(list((tmp_path/"cohort").glob("role-*/tasks/*.jsonl")))==20
    assert summary["provenance"]["roles"][0]["native_json"]==80
    for changed in (
        lambda p:p["roles"][0]["artifact"].update(sha256="d"*64),
        lambda p:p["roles"][1]["source_artifact"].update(sha256="d"*64),
        lambda p:p["roles"][0].update(kl={}),
        lambda p:p["roles"][0].update(task_layers=42),
        lambda p:p["roles"][0].update(vram_layers=[43,42]),
        lambda p:p["binaries"].update({"llama-bench":"d"*64}),
        lambda p:p["gpu"].update(uuid=SECRET),
        lambda p:p["roles"][3].update(native_json=0),
        lambda p:p.update(raw=SECRET),
    ):
        p=copy.deepcopy(summary["provenance"]); changed(p)
        with pytest.raises(ValueError):
            e.validate_provenance(e.NEMOTRON,p)
    with pytest.raises(ValueError):
        e.verify_archive(path.read_bytes(),e.QWEN,*SOURCE)


@pytest.mark.parametrize("failure",["receipt","local","partial","bad-native","bad-count","bad-vram","bad-bench","bad-bench-utf8","wrong-bins","low-storage","late-source"])
def test_fail_closed(offline,tmp_path,monkeypatch,failure):
    prior,*_=offline
    if failure=="receipt":
        prior.write_bytes(b"tampered")
    elif failure=="local":
        monkeypatch.setattr(ladder,"download",lambda *a:({},e.NEMOTRON_PINS[0],(1,"a"*64)))
    elif failure=="partial":
        @contextmanager
        def server(path,log,**kwargs):
            log.write_text("load_tensors: offloaded 42/43 layers to GPU\n")
            log.chmod(0o600)
            yield
        monkeypatch.setattr(ladder.llama,"server",server)
    elif failure=="bad-native":
        monkeypatch.setattr(runtime,"chat",lambda *a:{"content":SECRET,"tool_calls":[]})
    elif failure=="bad-count":
        monkeypatch.setattr(runtime,"run_all",lambda fn,items,n:list(map(fn,items[:-1])))
    elif failure=="bad-vram":
        monkeypatch.setattr(ladder.llama,"measure_vram",lambda *a:{"fits":False})
    elif failure=="bad-bench":
        monkeypatch.setattr(ladder.subprocess,"run",lambda *a,**kw:SimpleNamespace(stdout=b"[]"))
    elif failure=="bad-bench-utf8":
        monkeypatch.setattr(ladder.subprocess,"run",lambda *a,**kw:SimpleNamespace(stdout=b"[\xc4...]"))
    elif failure=="wrong-bins":
        monkeypatch.setattr(ladder,"binaries",lambda:{n:"c"*64 for n in ladder.BINS})
    elif failure=="low-storage":
        monkeypatch.setattr(ladder.shutil,"disk_usage",lambda p:SimpleNamespace(free=0))
    elif failure=="late-source":
        count=[]
        def check(*args):
            count.append(1)
            if len(count)>1:
                raise ValueError("source changed")
        monkeypatch.setattr(runtime,"check_source",check)
    with pytest.raises(ValueError):
        ladder.execute(tmp_path,prior,*SOURCE)
    assert not (tmp_path/"scores.zip").exists()


def test_cli_entry_point_only_with_explicit_flag(offline,tmp_path,monkeypatch,capsys):
    import sys
    prior,*_=offline
    args=["nemotron",str(tmp_path),"--compatibility",str(prior),"--source-commit",SOURCE[0],
          "--source-tree",SOURCE[1],"--budget-minutes","225"]
    monkeypatch.setattr(sys,"argv",args)
    with pytest.raises(SystemExit):
        ladder.main()
    assert not (tmp_path/"scores.zip").exists()
    capsys.readouterr()
    monkeypatch.setattr(sys,"argv",args+["--fresh-five-suite"])
    monkeypatch.setattr(ladder.os,"getsid",lambda _:ladder.os.getpid())
    ladder.main()
    assert capsys.readouterr().out=="Nemotron five-suite scores privately derived; no output published\n"
    assert e.verify_archive((tmp_path/"scores.zip").read_bytes(),e.NEMOTRON,*SOURCE)["total_requests"]==1744


@pytest.mark.parametrize("mutate",[
    lambda d:d["tasks"][0].update(layers=42),
    lambda d:d["tasks"][0].update(native_json=0),
    lambda d:d["roles"][0].update(local_sha256="a"*64),
    lambda d:d["roles"].reverse(),
    lambda d:d["hardware"].update(physical_index=False),
    lambda d:d.update(raw=SECRET),
    lambda d:d["binaries"].update({"llama-server":"a"*64}),
])
def test_prior_schema_must_match_even_with_replaced_digest(tmp_path,monkeypatch,mutate):
    prior=tmp_path/"prior.json"
    doc=ladder.expected_compatibility()
    mutate(doc)
    raw=e.canonical(doc);prior.write_bytes(raw)
    monkeypatch.setitem(e.COMPATIBILITY,e.NEMOTRON,(len(raw),e.sha(raw)))
    with pytest.raises(ValueError,match="compatibility receipt invalid"):
        ladder.compatibility_receipt(prior,tmp_path)


def test_reference_conversion_accepts_binary_diagnostics_not_wrong_build(tmp_path,monkeypatch):
    import hashlib
    path=tmp_path/"source"; local=tmp_path/"derived"
    model=SimpleNamespace(quants={"BF16":"source"},dir=tmp_path,path=lambda r:local)
    source=(6,hashlib.sha256(b"source").hexdigest());derived=(7,hashlib.sha256(b"derived").hexdigest())
    monkeypatch.setitem(ladder.PINS,"BF16",source)
    monkeypatch.setattr(ladder,"get_hf_file_metadata",lambda *a,**k:SimpleNamespace(commit_hash=ladder.REVISION,size=source[0],etag=source[1]))
    def remote(*args,**kwargs):
        assert kwargs["token"] is False and kwargs["force_download"] is True
        path.write_bytes(b"source");return str(path)
    monkeypatch.setattr(ladder,"hf_hub_download",remote)
    calls=[]
    def header(p,*,model_metadata):
        assert model_metadata is True
        calls.append(p);return {"parameters_by_type":{"BF16" if p==path else "F16":1}}
    monkeypatch.setattr(ladder.recipe,"local_header",header)
    monkeypatch.setattr(ladder,"check_header",lambda _:None)
    monkeypatch.setattr(ladder.recipe,"require_shapes",lambda *a:None)
    build=b"build 13350, commit 557d16642\n"
    def convert(args,**kwargs):
        assert kwargs=={"check":True,"capture_output":True,"timeout":1800}
        assert args[-3:]==[str(path),str(local),"F16"]
        local.write_bytes(b"derived")
        return SimpleNamespace(stdout=build,stderr=b"truncated metadata \xc4...")
    monkeypatch.setattr(ladder.subprocess,"run",convert)
    _,actual_source,actual_local=ladder.download(model,"BF16",None)
    assert calls==[path,local] and actual_source==source and actual_local==derived and not path.exists()
    local.unlink();calls.clear();build=b"build 13350, commit 12345678\n"
    with pytest.raises(ValueError,match="missing or unexpected llama.cpp build identifier"):
        ladder.download(model,"BF16",None)
    assert calls==[path] and path.exists()


def test_exact_compatible_binary_pins_before_any_execution(tmp_path,monkeypatch):
    bindir=tmp_path/"binaries";bindir.mkdir()
    for name in ladder.BINS:
        path=bindir/name;path.write_bytes(name.encode());path.chmod(0o700)
    monkeypatch.setattr(ladder.config,"LLAMA_DIR",bindir)
    monkeypatch.setattr(ladder.config,"llama_build",forbidden)
    monkeypatch.setattr(ladder.subprocess,"run",forbidden)
    with pytest.raises(ValueError,match="compatible executable pins differ"):
        ladder.binaries()
