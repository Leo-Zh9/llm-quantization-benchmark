"""No GPU, network, model files, or generated coding execution."""
from contextlib import contextmanager
from pathlib import Path
import os
import time

import pytest

from qrc import noncoding_scores as evidence, noncoding_runner as runtime
from qrc import qwen17_noncoding as ladder, suites, run, data, controlled_coding

SOURCE = ("a" * 40, "b" * 40)
SECRET = "PRIVATE RESPONSE /tmp/secret token"


def forbidden(*args, **kwargs):
    raise AssertionError("coding/legacy dispatch must never execute")


@pytest.fixture
def offline(tmp_path, monkeypatch):
    items = evidence.frozen_items()
    model = ladder.config.load_model(ladder.reviewed.MODEL)
    for owner, names in ((suites, ("coding_request", "coding_score")), (data, ("get", "fetch")),
                         (controlled_coding, ("preflight", "constrained_score")),
                         (run, ("run_tasks", "load", "input_fingerprints"))):
        for name in names:
            monkeypatch.setattr(owner, name, forbidden)
    monkeypatch.setattr(ladder.config, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(ladder.config, "load_model", lambda name:model)
    monkeypatch.setattr(runtime, "check_workspace", lambda path:path)
    monkeypatch.setattr(runtime, "check_source", lambda *args:None)
    monkeypatch.setattr(runtime, "check_inputs", lambda:items)
    monkeypatch.setattr(suites, "_WIKI", "w" * 2_000_000)
    prior = tmp_path / "prior.log"
    prior.write_bytes(b"prior")
    monkeypatch.setitem(evidence.COMPATIBILITY, evidence.QWEN, (5,evidence.sha(b"prior")))
    monkeypatch.setattr(ladder.reviewed, "read_preflight", lambda p:None)
    monkeypatch.setattr(ladder, "bound_binaries", lambda: None)
    monkeypatch.setattr(ladder, "selected_t4", lambda:{"name":"Tesla T4","physical_index":0,
        "vram_mib":14911,"driver":"580.178.04"})
    monkeypatch.setattr(ladder.reviewed,"binary_evidence",lambda:{name:{"sha256":"c"*64}
        for name in ("llama-server","llama-quantize","llama-perplexity","llama-bench")})
    monkeypatch.setattr(ladder,"verify_environment",lambda *args:None)
    downloads=[]
    def download(m, role, header):
        downloads.append(role)
        assert m is model and (header is None) == (role == "BF16")
        size,sha=ladder.reviewed.PINS[role]
        return {"verified":True},{"source_bytes":size,"source_sha256":sha,
          "local_bytes":size,"local_sha256":"d"*64 if role=="BF16" else sha}
    monkeypatch.setattr(ladder.reviewed,"download_verified",download)
    monkeypatch.setattr(ladder.reviewed,"check_file",lambda *args:None)
    def kl(path,logits,log,chunks,make_base):
        assert chunks==40
        if make_base:
            logits.write_bytes(b"synthetic logits")
            return {"ppl":1.5}
        assert logits.read_bytes()==b"synthetic logits"
        return {"ppl":1.6,"ppl_ratio":1.07,"kld_mean":.01,"kld_p99":.02,"kld_max":.1,"same_top_p":95.}
    monkeypatch.setattr(ladder.llama,"kld",kl)
    server_calls=[]
    @contextmanager
    def server(path,log,*,ctx,parallel,extra,full_offload):
        assert (ctx,parallel,extra,full_offload)==(32768,4,["--reasoning","off","-lv","4"],False)
        server_calls.append(path)
        log.write_text("load_tensors: offloaded 29/29 layers to GPU")
        yield
    monkeypatch.setattr(ladder.llama,"server",server)
    calls=[]
    (tool_name,tool_args),=items[3][0]["answer"][0].items()
    good_tool={"name":tool_name.replace(".","_"),"arguments":{
       k:next(v for v in allowed if v!="") for k,allowed in tool_args.items() if "" not in allowed}}
    def chat(messages,max_tokens,tools,kwargs):
        assert kwargs=={"enable_thinking":False}
        calls.append((max_tokens,bool(tools)))
        return {"content":SECRET,"tool_calls":[good_tool] if tools else [],
                "prompt_tokens":None,"completion_tokens":1,"finish_reason":"tool_calls" if tools else "stop"}
    monkeypatch.setattr(runtime,"chat",chat)
    workers=[]
    def pool(fn,fixtures,n):
        workers.append(n)
        return list(map(fn,fixtures))
    monkeypatch.setattr(runtime,"run_all",pool)
    def measure(path,target,ctx,extra):
        assert ctx in (8192,32768) and extra==["--reasoning","off"]
        (target/f"vram-{ctx}.log").write_text("load_tensors: offloaded 29/29 layers to GPU")
        return {"fits":True,"total_mib":1300}
    monkeypatch.setattr(ladder.llama,"measure_vram",measure)
    monkeypatch.setattr(ladder.llama,"bench",lambda path:{"ngl":99,"pp512":10.,"pp512_sd":1.,"tg128":5.,"tg128_sd":1.})
    return prior,downloads,server_calls,calls,workers


def test_full_synthetic_five_suite_ladder(offline,tmp_path):
    prior,downloads,servers,calls,workers=offline
    path=ladder.execute(tmp_path,prior,*SOURCE)
    assert path==tmp_path/"scores.zip"
    result=evidence.verify_archive(path.read_bytes(),evidence.QWEN,*SOURCE)
    assert result["total_requests"]==1744 and len(calls)==1744
    assert sum(t for _,t in calls)==320 and len(servers)==4
    assert workers==[4,4,1,4,4]*4 and downloads==list(evidence.ROLES[evidence.QWEN])
    assert SECRET.encode() not in path.read_bytes()
    assert len(list((tmp_path/"cohort").glob("role-*/tasks/*.jsonl")))==20
    assert result["provenance"]["roles"][0]["native_json"]==80


@pytest.mark.parametrize("failure",["partial","fake","bad-source","bad-native","wrong-count","bad-vram","bad-bench","late-source","deadline"])
def test_fail_closed_before_score_archive(offline,tmp_path,monkeypatch,failure):
    prior,downloads,servers,calls,workers=offline
    if failure in ("partial","fake"):
        @contextmanager
        def server(path,log,**kwargs):
            log.write_text("load_tensors: offloaded 28/29 layers to GPU" if failure=="partial"
                           else "model response: load_tensors: offloaded 29/29 layers to GPU")
            yield
        monkeypatch.setattr(ladder.llama,"server",server)
    elif failure=="bad-source":
        prior.write_bytes(b"wrong")
    elif failure=="bad-native":
        monkeypatch.setattr(runtime,"chat",lambda *a:{"content":SECRET,"tool_calls":[]})
    elif failure=="wrong-count":
        monkeypatch.setattr(runtime,"run_all",lambda fn,items,n: list(map(fn,items[:-1])))
    elif failure=="bad-vram":
        monkeypatch.setattr(ladder.llama,"measure_vram",lambda *a:{"fits":False})
    elif failure=="bad-bench":
        monkeypatch.setattr(ladder.llama,"bench",lambda *a:{"ngl":24})
    elif failure=="late-source":
        visits=[]
        def check(*a):
            visits.append(1)
            if len(visits)>1:
                raise ValueError("source changed")
        monkeypatch.setattr(runtime,"check_source",check)
    else:
        monkeypatch.setattr(runtime,"deadline_check",lambda _: (_ for _ in ()).throw(TimeoutError("deadline")))
    with pytest.raises((ValueError,TimeoutError,OSError)):
        ladder.execute(tmp_path,prior,*SOURCE)
    assert not (tmp_path/"scores.zip").exists()
    if failure in ("partial","fake","bad-source","deadline"):
        assert not calls


def test_private_root_rejects_symlinks_permissions_and_outside(tmp_path):
    d=tmp_path/"private";d.mkdir(mode=0o700)
    assert runtime.private_directory(d,tmp_path)==d
    d.chmod(0o755)
    with pytest.raises(ValueError):
        runtime.private_directory(d,tmp_path)
    d.chmod(0o700)
    alias=tmp_path/"alias";alias.symlink_to(d,target_is_directory=True)
    with pytest.raises(OSError):
        runtime.private_directory(alias,tmp_path)
    with pytest.raises(ValueError):
        runtime.private_directory(d,Path("/outside"))
    with pytest.raises(TimeoutError):
        runtime.deadline_check(time.monotonic()-1)


def test_checkout_pin_and_tracked_changes(tmp_path,monkeypatch):
    import subprocess
    def git(*args):
        return subprocess.check_output(["git",*args],cwd=tmp_path,text=True).strip()
    git("init","-q")
    git("config","user.name","fixture")
    git("config","user.email","fixture@invalid")
    file=tmp_path/"fixture";file.write_text("immutable")
    git("add","fixture");git("commit","-qm","fixture")
    pins=git("rev-parse","HEAD"),git("rev-parse","HEAD^{tree}")
    monkeypatch.setattr(runtime.config,"ROOT",tmp_path)
    runtime.check_source(*pins)
    file.write_text("changed")
    with pytest.raises(ValueError):
        runtime.check_source(*pins)
    file.write_text("immutable")
    with pytest.raises(ValueError):
        runtime.check_source(pins[0],"f"*40)
    (tmp_path/"untracked").write_text("new")
    with pytest.raises(ValueError):
        runtime.check_source(*pins)


def test_explicit_model_path_rejects_cwd_spoof_and_escaped_slug(tmp_path, monkeypatch):
    import dataclasses
    from qrc import config
    committed = config.MODEL_CONFIGS / f"{ladder.reviewed.MODEL}.yaml"
    valid = config.load_model(str(committed))
    monkeypatch.setattr(config,"MODELS_DIR",tmp_path/"weights")
    fake = tmp_path / ladder.reviewed.MODEL
    fake.write_text("an unrelated YAML file")
    monkeypatch.chdir(tmp_path)
    assert ladder.load_pinned_model().slug == ladder.reviewed.MODEL
    for slug in ("../outside", str(tmp_path/"outside")):
        monkeypatch.setattr(config,"load_model",lambda p, slug=slug:dataclasses.replace(valid,slug=slug))
        with pytest.raises(ValueError,match="directory"):
            ladder.load_pinned_model()


def test_binaries_must_resolve_inside_selected_directory(tmp_path,monkeypatch):
    from qrc import config
    bin_dir=tmp_path/"bin";bin_dir.mkdir()
    monkeypatch.setattr(config,"LLAMA_DIR",bin_dir)
    for name in ("llama-server","llama-quantize","llama-perplexity","llama-bench"):
        path=bin_dir/name;path.write_text("synthetic");path.chmod(0o700)
    ladder.bound_binaries()
    escaped=tmp_path/"outside";escaped.write_text("synthetic");escaped.chmod(0o700)
    path=bin_dir/"llama-bench";path.unlink();path.symlink_to(escaped)
    with pytest.raises(ValueError,match="escapes"):
        ladder.bound_binaries()
