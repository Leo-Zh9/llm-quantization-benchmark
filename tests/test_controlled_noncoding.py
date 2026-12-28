"""Synthetic controlled cohort; never use a GPU, network, or coding scorer."""
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
import copy

import pytest

from qrc import controlled_noncoding as ladder, noncoding_runner as runtime, noncoding_scores as evidence
from qrc import controlled_coding, data, run, suites

SOURCE = ("a" * 40, "b" * 40)
PRIVATE = "PRIVATE GENERATED RESPONSE /tmp/raw-secret"


def forbidden(*args, **kwargs):
    raise AssertionError("legacy/coding/unknown task path")


def fake_manifest():
    outputs = {}
    for i, role in enumerate(ladder.smoke.FILES):
        size, digest = evidence.CONTROLLED_REFERENCE if not i else (100 + i, str(i) * 64)
        outputs[role] = {"header": {"file_bytes": size, "bits_per_parameter": evidence.CONTROLLED_BITS[i],
              "metadata": {"qwen35.block_count": 24}}, "sha256": digest,
              "packed_sha256": str(i + 1) * 64}
    return {"headers_before_validation": {"source": {"metadata": {"qwen35.block_count":24}}},
        "source":{"bytes":evidence.CONTROLLED_SOURCE[0],"sha256":evidence.CONTROLLED_SOURCE[1]},
        "threads":4,"calibration":{"text_sha256":evidence.TRAIN_SHA,"matrix_sha256":"f"*64,
                "recorded_chunks":128,"recorded_chunk_size":512,"matrix_tensor_count":744,
                "completion_evidence":"matrix metadata and final save log agree","coverage_warnings":[]},
        "coverage":{"k-cal":[],"iq-cal":[]},"layouts":copy.deepcopy(evidence.CONTROLLED_LAYOUTS),
        "pair_comparisons":{k:{"total_tensors_by_type":{"F32":120,"Q4_K":200},
                  "changed_tensors_by_type":{"Q4_K":150}} for k in ("k","iq")},
        "outputs":outputs, "gpu":{"name":"Tesla T4","physical_index":0,"vram_mib":14911,
                  "driver":"580.178.04"}}


@pytest.fixture
def offline(tmp_path, monkeypatch):
    items=evidence.frozen_items()
    model=SimpleNamespace(server_args=["--reasoning","off"],chat_template_kwargs={"enable_thinking":False},
            path=lambda name:tmp_path/(name+".gguf"),manifest_sha256="a"*64)
    manifest=fake_manifest()
    prior_manifest=copy.deepcopy(manifest)
    prior={"input_sha256":evidence.INPUTS,"scoring_sha256":evidence.SCORERS,
           "task_settings":{"context":32768,"slots":4,"longctx_workers":1,
               "server_args":["--reasoning","off"],"chat_template_kwargs":{"enable_thinking":False},
               "full_offload":True,"log_verbosity":4}}
    path=tmp_path/"prior.zip";path.write_bytes(b"prior")
    monkeypatch.setitem(evidence.COMPATIBILITY,evidence.CONTROLLED,(5,evidence.sha(b"prior")))
    monkeypatch.setattr(ladder.reviewed,"read_preflight",lambda _: (prior,prior_manifest))
    monkeypatch.setattr(runtime,"check_workspace",lambda p:p)
    monkeypatch.setattr(runtime,"check_source",lambda *_:None)
    monkeypatch.setattr(runtime,"check_inputs",lambda:items)
    monkeypatch.setattr(ladder,"pinned_model",lambda:model)
    monkeypatch.setattr(ladder.config,"MODELS_DIR",tmp_path/"models")
    monkeypatch.setattr(ladder.reviewed,"require_initial_gpu",lambda:None)
    monkeypatch.setattr(ladder,"binary_pins",lambda:{n:"e"*64 for n in ladder.TOOLS})
    monkeypatch.setattr(ladder,"verify_environment",lambda *_:None)
    calls=[];workers=[];active=[None];generation=[];validated=[];measurements=[]
    def generate(root,budget_minutes):
        assert budget_minutes==105 and not root.exists()
        root.mkdir();generation.append(root)
    def validate(root):
        assert root==generation[0];validated.append(root)
        return model,manifest
    def compare(new,old):
        assert new is manifest and old is prior_manifest
        validated.append("contrast")
    monkeypatch.setattr(ladder.recipe,"execute",generate)
    monkeypatch.setattr(ladder.smoke,"validate_generation",validate)
    monkeypatch.setattr(ladder.reviewed,"compare_generation",compare)
    monkeypatch.setattr(ladder.smoke,"LocalModel",lambda *_:model)
    monkeypatch.setattr(suites,"_WIKI","w"*2_000_000)
    for module,names in ((suites,("coding_request","coding_score")),(data,("get","fetch")),
                         (controlled_coding,("preflight","constrained_score")),
                         (run,("run_tasks","load","input_fingerprints")),
                         (ladder.reviewed,("execute","private_archive","read_run","protocol"))):
        for name in names: monkeypatch.setattr(module,name,forbidden)
    monkeypatch.setattr(ladder.llama,"kld",forbidden)
    server_calls=[]
    @contextmanager
    def server(model_path,log,*,ctx,parallel,extra,full_offload):
        assert (ctx,parallel,extra,full_offload)==(32768,4,["--reasoning","off","-lv","4"],True)
        server_calls.append(model_path);active[0]=model_path.stem
        log.write_text("load_tensors: offloaded 25/25 layers to GPU")
        yield
        active[0]=None
    monkeypatch.setattr(ladder.llama,"server",server)
    (name,args),=items[3][0]["answer"][0].items()
    good={"name":name.replace(".","_"),"arguments":{k:next(v for v in allowed if v!="")
                      for k,allowed in args.items() if "" not in allowed}}
    def chat(messages,max_tokens,tools,kwargs):
        assert active[0] is not None and kwargs=={"enable_thinking":False}
        calls.append((active[0],max_tokens,bool(tools)))
        # An uncalibrated role with genuinely zero native JSON is retained.
        response_calls = []
        if tools:
            if active[0] == "reference":
                response_calls = [good]
            elif active[0] == "k-none":
                response_calls = [{"name":"shell","arguments":{"__unparsed__":"python -c 'print(123)'"}}]
            else:
                response_calls = [{"name":"shell","arguments":{"cmd":"python -c 'print(123)'",
                                    "url":"https://example.invalid/private"}}]
        return {"content":PRIVATE,"tool_calls":response_calls,"prompt_tokens":None,
                "completion_tokens":1,"finish_reason":"tool_calls" if tools else "stop"}
    monkeypatch.setattr(runtime,"chat",chat)
    def pool(fn,fixtures,n):
        workers.append(n);return list(map(fn,fixtures))
    monkeypatch.setattr(runtime,"run_all",pool)
    def measure(path,target,ctx,extra):
        assert len(server_calls)==6 and ctx in (8192,32768) and extra==["--reasoning","off"]
        measurements.append((path.stem,ctx))
        (target/f"vram-{ctx}.log").write_text("load_tensors: offloaded 25/25 layers to GPU")
        return {"fits":True,"total_mib":1300}
    monkeypatch.setattr(ladder.llama,"measure_vram",measure)
    def bench(path):
        measurements.append((path.stem,"bench"))
        return {"ngl":99,"pp512":10.,"pp512_sd":1.,"tg128":5.,"tg128_sd":0.}
    monkeypatch.setattr(ladder.llama,"bench",bench)
    return SimpleNamespace(path=path,manifest=manifest,prior=prior,calls=calls,workers=workers,
            servers=server_calls,measurements=measurements,generation=generation,validated=validated)


def test_all_frozen_items_fresh_repeat_and_zero_native_quantized_role(offline,tmp_path):
    path=ladder.execute(tmp_path,offline.path,*SOURCE)
    summary=evidence.verify_archive(path.read_bytes(),evidence.CONTROLLED,*SOURCE)
    assert summary["total_requests"]==len(offline.calls)==2616
    assert [p.stem for p in offline.servers]==["reference","k-none","k-cal","iq-none","iq-cal","reference"]
    assert offline.workers==[4,4,1,4,4]*6
    assert sum(t for _,_,t in offline.calls)==480
    assert len(offline.generation)==1 and len(offline.validated)==2
    assert offline.measurements==[(role,probe) for role in ladder.smoke.FILES for probe in (8192,32768,"bench")]
    assert len(list((tmp_path/"cohort").glob("tasks-*/*.jsonl")))==30
    assert [r["native_json"] for r in summary["provenance"]["roles"]]==[80,0,80,80,80,80]
    assert summary["provenance"]["roles"][0]["artifact"]==summary["provenance"]["roles"][5]["artifact"]
    assert "bench" not in summary["provenance"]["roles"][5]
    assert PRIVATE.encode() not in path.read_bytes() and b"python -c" not in path.read_bytes()
    assert b"example.invalid" not in path.read_bytes()
    assert "reference_repeat_minus_reference" in summary["analysis"]["contrasts"]


@pytest.mark.parametrize("failure",["prior","protocol","matrix","matrix-count","layout","same-artifact","bad-pair","bad-ref",
    "partial","fake","native-reference","missing-row","bad-speed","bad-bench","late-source","deadline"])
def test_failures_leave_no_derivative(offline,tmp_path,monkeypatch,failure):
    if failure=="prior":offline.path.write_bytes(b"changed")
    elif failure=="protocol":offline.prior["task_settings"]["slots"]=2
    elif failure=="matrix":offline.manifest["calibration"]["recorded_chunks"]=127
    elif failure=="matrix-count":offline.manifest["calibration"]["matrix_tensor_count"]=743
    elif failure=="layout":offline.manifest["layouts"]["iq"]["assignment_sha256"]="e"*64
    elif failure=="same-artifact":offline.manifest["outputs"]["k-cal"]["sha256"]=offline.manifest["outputs"]["k-none"]["sha256"]
    elif failure=="bad-pair":offline.manifest["pair_comparisons"]["k"]["changed_tensors_by_type"]["F32"]=1
    elif failure=="bad-ref":offline.manifest["outputs"]["reference"]["sha256"]="e"*64
    elif failure in ("partial","fake"):
        @contextmanager
        def server(path,log,**kwargs):
            log.write_text("load_tensors: offloaded 24/25 layers to GPU" if failure=="partial" else
                           "model output: load_tensors: offloaded 25/25 layers to GPU")
            yield
        monkeypatch.setattr(ladder.llama,"server",server)
    elif failure=="native-reference":
        monkeypatch.setattr(runtime,"chat",lambda *_:{"content":PRIVATE,"tool_calls":[]})
    elif failure=="missing-row":
        monkeypatch.setattr(runtime,"run_all",lambda fn,items,n:list(map(fn,items[:-1])))
    elif failure=="bad-speed":
        monkeypatch.setattr(ladder.llama,"measure_vram",lambda *a:{"fits":False})
    elif failure=="bad-bench":
        monkeypatch.setattr(ladder.llama,"bench",lambda *a:{"ngl":24})
    elif failure=="late-source":
        seen=[]
        def check(*_):
            seen.append(1)
            if len(seen)>1:raise ValueError("source changed")
        monkeypatch.setattr(runtime,"check_source",check)
    else:
        monkeypatch.setattr(runtime,"deadline_check",lambda *_:(_ for _ in ()).throw(TimeoutError("deadline")))
    with pytest.raises((ValueError,TimeoutError,OSError)):
        ladder.execute(tmp_path,offline.path,*SOURCE)
    assert not (tmp_path/"scores.zip").exists()
    if failure in ("prior","protocol","deadline"):assert not offline.generation
    if failure in ("prior","protocol","deadline","matrix","layout","same-artifact","bad-pair","bad-ref","partial","fake"):
        assert not offline.calls


def test_pinned_model_config_actual_checkout():
    model=ladder.pinned_model()
    assert model.repo=="unsloth/Qwen3.5-2B-GGUF" and model.revision==ladder.recipe.REVISION
