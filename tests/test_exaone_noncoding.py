"""Offline entry-point tests; no GPU, model downloads, or generated code."""

import copy
import os
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from qrc import data, noncoding_scores as e, noncoding_runner as runtime
from qrc import controlled_coding, exaone_noncoding as ladder, suites, run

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
    receipt={"status":"compatibility_only","source_commit":ladder.COMPAT_SOURCE,
             "source_tree":ladder.COMPAT_TREE,"model_revision":ladder.REVISION,"model_repo":ladder.REPO,
             "license":ladder.LICENSE,"build":ladder.BUILD,"total_requests":402,
             "coding_executed":False,"grading_allowed":False,"raw_exported":False,
             "roles":[{"source_bytes":p[0],"source_sha256":p[1],
                       "local_bytes":(e.EXAONE_REFERENCE if i==0 else p)[0],
                       "local_sha256":(e.EXAONE_REFERENCE if i==0 else p)[1]}
                     for i,p in enumerate(e.EXAONE_PINS)]}
    raw=e.canonical(receipt)
    prior.write_bytes(raw); prior.chmod(0o600)
    monkeypatch.setitem(e.COMPATIBILITY,e.EXAONE,(len(raw),e.sha(raw)))
    monkeypatch.setattr(ladder.recipe,"selected_gpu",lambda:{"name":"Tesla T4","physical_index":0,
        "vram_mib":15360,"driver":"580.178.04"})
    monkeypatch.setattr(ladder,"binaries",lambda:{n:"c"*64 for n in ladder.BINS})
    monkeypatch.setattr(ladder,"same_hardware",lambda *a:None)
    downloads=[]
    files={}
    def download(m,role,header):
        downloads.append(role)
        assert m.quants==model.quants and (header is None)==(role=="BF16")
        src=ladder.PINS[role]
        local=e.EXAONE_REFERENCE if role=="BF16" else src
        files[m.path(role)]=local
        return {},src,local
    monkeypatch.setattr(ladder,"download",download)
    monkeypatch.setattr(ladder,"file_pin",lambda path:files[path])
    servers=[]
    @contextmanager
    def server(path,log,*,ctx,parallel,extra,full_offload):
        assert (ctx,parallel,extra,full_offload)==(32768,4,["--reasoning","off","-lv","4"],False)
        servers.append(path)
        log.write_text("load_tensors: offloaded 31/31 layers to GPU\n")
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
        log.write_text("load_tensors: offloaded 31/31 layers to GPU\n")
        log.chmod(0o600)
        return {"fits":True,"total_mib":1300}
    monkeypatch.setattr(ladder.llama,"measure_vram",measure)
    def bench(args,**kwargs):
        assert args[3:]==["-ngl","99","-fa","1","-p","512","-n","128","-r","3","-o","json"]
        assert kwargs["check"] is True
        return SimpleNamespace(stdout='[{"n_prompt":512,"n_gen":0,"avg_ts":10,"stddev_ts":1},'
                                      '{"n_prompt":0,"n_gen":128,"avg_ts":5,"stddev_ts":1}]')
    monkeypatch.setattr(ladder.subprocess,"run",bench)
    return prior,downloads,servers,calls,workers


def test_frozen_entry_point_regrades_1744_items(offline,tmp_path):
    prior,downloads,servers,calls,workers=offline
    path=ladder.execute(tmp_path,prior,*SOURCE)
    summary=e.verify_archive(path.read_bytes(),e.EXAONE,*SOURCE)
    assert path==tmp_path/"scores.zip"
    assert summary["total_requests"]==len(calls)==1744
    assert summary["model_license"]==e.EXAONE_LICENSE
    assert summary["kl_chunks"] is None and summary["kl_full_offload_attested"] is None
    assert sum(t for _,t in calls)==320 and len(servers)==4
    assert workers==[4,4,1,4,4]*4 and downloads==list(e.ROLES[e.EXAONE])
    assert SECRET.encode() not in path.read_bytes()
    assert len(list((tmp_path/"cohort").glob("role-*/tasks/*.jsonl")))==20
    assert summary["provenance"]["roles"][0]["native_json"]==80
    for changed in (
        lambda p:p["roles"][0]["artifact"].update(sha256="d"*64),
        lambda p:p["roles"][1]["source_artifact"].update(sha256="d"*64),
        lambda p:p["roles"][0].update(kl={}),
        lambda p:p["roles"][0].update(task_layers=30),
        lambda p:p["gpu"].update(uuid=SECRET),
        lambda p:p["roles"][3].update(native_json=0),
        lambda p:p.update(raw=SECRET),
    ):
        p=copy.deepcopy(summary["provenance"]); changed(p)
        with pytest.raises(ValueError):
            e.validate_provenance(e.EXAONE,p)
    with pytest.raises(ValueError):
        e.verify_archive(path.read_bytes(),e.QWEN,*SOURCE)


@pytest.mark.parametrize("failure",["receipt","local","partial","bad-native","bad-count","bad-vram","bad-bench","late-source"])
def test_fail_closed(offline,tmp_path,monkeypatch,failure):
    prior,*_=offline
    if failure=="receipt":
        prior.write_bytes(b"tampered")
    elif failure=="local":
        monkeypatch.setattr(ladder,"download",lambda *a:({},e.EXAONE_PINS[0],(1,"a"*64)))
    elif failure=="partial":
        @contextmanager
        def server(path,log,**kwargs):
            log.write_text("load_tensors: offloaded 30/31 layers to GPU\n")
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
        monkeypatch.setattr(ladder.subprocess,"run",lambda *a,**kw:SimpleNamespace(stdout="[]"))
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
