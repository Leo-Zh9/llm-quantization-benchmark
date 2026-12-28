import copy
import io
import json
import os
import zipfile
from pathlib import Path

import pytest

from qrc import noncoding_scores as s, suites

SOURCE = ("a" * 40, "b" * 40)
SECRET = "private prompt tool arguments /tmp/secret-token content"
H = "a" * 64


def pin(size=100, digest=H):
    return {"bytes": size, "sha256": digest}


def provenance(cohort):
    rows = []
    for i, _ in enumerate(s.ROLES[cohort]):
        role = {"role_id":i,"artifact": pin(), "task_layers": 25 if cohort == s.CONTROLLED else 29, "native_json": 1}
        if not (cohort == s.CONTROLLED and i == 5):
            role.update(vram_mib=[1800, 2900], vram_layers=[role["task_layers"]]*2,
                        bench={"ngl":99, "pp512":12., "pp512_sd":1., "tg128":5., "tg128_sd":0.})
        if cohort == s.CONTROLLED:
            role.update(packed_sha256=str(i) * 64 if i not in (0,5) else H, bits_per_parameter=s.CONTROLLED_BITS[i])
            if i not in (0,5): role["artifact"] = pin(digest=str(i)*64)
            if i in (0,5):role["artifact"]=pin(*s.CONTROLLED_REFERENCE)
        else:
            role["source_artifact"] = pin(*s.QWEN_PINS[i])
            if i:
                role["artifact"] = dict(role["source_artifact"])
            role["kl"] = {"ppl": 1.5} if i == 0 else {"ppl": 1.6, "ppl_ratio": 1.07,
                "kld_mean": .01, "kld_p99": .02, "kld_max": .1, "same_top_p": 95.}
        rows.append(role)
    out = {"gpu":{"name":"Tesla T4","physical_index":0,"vram_mib":14911,
                  "driver":"580.178.04","same_device_verified":True},
           "binaries":{name:H for name in ("llama-server","llama-quantize","llama-bench",
                        "llama-imatrix" if cohort == s.CONTROLLED else "llama-perplexity")}, "roles":rows}
    if cohort == s.CONTROLLED:
        out["generation"] = {"manifest_sha256":H,"source_artifact":pin(*s.CONTROLLED_SOURCE),
            "train_sha256":s.TRAIN_SHA,"matrix_sha256":H,"chunks":128,"chunk_size":512,"threads":4,
            "matrix_tensor_count":744,"matrix_completion_verified":True,"no_reported_coverage_gaps":True,
            "layouts":copy.deepcopy(s.CONTROLLED_LAYOUTS),
            "pair_counts":{name:{"total_tensors":320,"changed_quantized_tensors":150,"changed_nonquantized_tensors":0}
                           for name in ("k","iq")}}
    else:
        out["reference_logits"] = pin()
    return out


def values(cohort):
    # Nontrivial deterministic paired vectors, including gains/losses.
    return [[[((i+j+k) % (j+2)) != 0 for i in range(n)] for j,n in enumerate(s.COUNTS)]
             for k in range(len(s.ROLES[cohort]))]


def members(cohort):
    n = len(s.ROLES[cohort])
    return s.compose(cohort,*SOURCE,provenance(cohort),values(cohort),[[H]*5 for _ in range(n)],[1]*n)


@pytest.fixture(scope="module",params=[s.CONTROLLED,s.QWEN])
def checked(request):
    cohort = request.param
    member = members(cohort)
    raw = s.archive_bytes(member)
    return cohort, member, raw


def test_canonical_archive_recomputed(checked):
    cohort, member, raw = checked
    result = s.verify_archive(raw,cohort,*SOURCE)
    assert result["total_requests"] == len(s.ROLES[cohort])*436
    assert result["excluded_suites"] == [0] and not result["coding_executed"]
    assert result["analysis"] == s.analyze(cohort,values(cohort))
    assert len(member) == len(s.ROLES[cohort])+1
    assert SECRET.encode() not in raw
    for i in range(len(s.ROLES[cohort])):
        assert len(member[f"{i}.csv"].splitlines()) == 437
        assert s.read_csv(member[f"{i}.csv"]) == values(cohort)[i]


def test_privacy_and_invalid_provenance_rejected():
    for change in (
        lambda x:x["gpu"].update(driver=SECRET),
        lambda x:x["gpu"].update(uuid=SECRET),
        lambda x:x["roles"][0].update(prompt=SECRET),
        lambda x:x["roles"][0]["artifact"].update(sha256=SECRET),
        lambda x:x["roles"][0]["artifact"].update(bytes=True),
        lambda x:x["roles"][0].update(task_layers=28),
        lambda x:x["roles"][0]["bench"].update(pp512=float("nan")),
        lambda x:x["roles"][0]["kl"].update(ppl=float("inf")),
        lambda x:x["roles"][1]["source_artifact"].update(sha256=H),
        lambda x:x["roles"][0].update(artifact=x["roles"][0]["source_artifact"]),
        lambda x:x["roles"].pop(),
        lambda x:x["roles"].reverse(),
    ):
        p = provenance(s.QWEN); change(p)
        with pytest.raises(ValueError):
            s.validate_provenance(s.QWEN,p)
    for text in (b'{"x":NaN}',b'{"x":Infinity}',b'{"x":1e999}',b'{"x":1,"x":2}'):
        with pytest.raises(ValueError):
            s.strict_json(text)


def test_incomplete_duplicate_noncanonical_csv_and_summary(checked):
    cohort, member, _ = checked
    for alter in (
        lambda x:x.pop("0.csv"),
        lambda x:x.update({"extra.json":b"{}"}),
        lambda x:x.update({"0.csv":x["0.csv"].replace(b"1,1,",b"1,0,",1)}),
        lambda x:x.update({"0.csv":x["0.csv"].replace(b"1,0,0",b"1,0,2",1)}),
        lambda x:x.update({"0.csv":x["0.csv"] + b"\n"}),
    ):
        bad = dict(member);alter(bad)
        with pytest.raises(ValueError):
            s.verify_members(bad,cohort,*SOURCE)
    for key, value in (("extra",SECRET),("coding_executed",True),("total_requests",0),
                       ("source_commit","c"*40),("csv_sha256",[H])):
        bad = dict(member); m = json.loads(bad["summary.json"]);m[key] = value
        bad["summary.json"] = s.canonical(m)
        with pytest.raises(ValueError):
            s.verify_members(bad,cohort,*SOURCE)


def test_archive_member_crc_size_and_metadata(checked):
    cohort, member, raw = checked
    for extra in ("../raw.json", "0.csv", "secret.log"):
        out=io.BytesIO()
        with zipfile.ZipFile(out,"w") as z:
            for name,data in member.items():
                z.writestr(name,data)
            if extra=="0.csv":
                with pytest.warns(UserWarning):
                    z.writestr(extra,b"raw")
            else:
                z.writestr(extra,b"raw")
        with pytest.raises(ValueError):
            s.verify_archive(out.getvalue(),cohort,*SOURCE)
    assert raw.count(s.CSV_HEADER.encode()) == len(s.ROLES[cohort])
    i=raw.index(s.CSV_HEADER.encode())
    corrupt=raw[:i]+bytes([raw[i]^1])+raw[i+1:]
    with pytest.raises((ValueError,zipfile.BadZipFile)):
        s.verify_archive(corrupt,cohort,*SOURCE)
    with pytest.raises(ValueError):
        s.verify_archive(raw+b"\0"*s.MAX_ZIP,cohort,*SOURCE)
    bad=dict(member);bad["summary.json"]=b"x"*(s.MAX_SUMMARY+1)
    with pytest.raises(ValueError):
        s.verify_archive(s.archive_bytes(bad),cohort,*SOURCE)


def test_actual_frozen_five_suite_regrade_and_no_coding(tmp_path,monkeypatch):
    def forbidden(*args,**kwargs):
        raise AssertionError("coding must never execute")
    monkeypatch.setattr(suites,"coding_score",forbidden)
    monkeypatch.setattr(suites,"coding_request",forbidden)
    monkeypatch.setattr(suites.subprocess,"run",forbidden)
    fixtures=s.frozen_items()
    selected=(suites.math_score,suites.reasoning_score,suites.longctx_score,suites.tools_score,suites.instruct_score)
    paths=[]
    for role in range(4):
        files=[]
        for sid,items in enumerate(fixtures):
            p=tmp_path/f"{role}-{sid}.jsonl"
            rows=[]
            for i,item in enumerate(items):
                # Tool-call text is data only. It can resemble a command but is never run.
                resp={"content":SECRET,"tool_calls":[{"name":"shell","arguments":{"command":SECRET}}] if sid==3 else []}
                if sid==3 and i==0:
                    (name,args),=item["answer"][0].items()
                    resp["tool_calls"]=[{"name":name.replace(".","_"),"arguments":{k:next(v for v in allowed if v!="") for k,allowed in args.items() if "" not in allowed}}]
                    assert selected[sid](item,resp)
                rows.append({"id":s.item_id(item),"ok":selected[sid](item,resp),**resp,
                             "content_chars":len(resp["content"]),"prompt_tokens":1,"completion_tokens":1,"finish":"stop"})
            p.write_bytes(b"".join(s.canonical(row) for row in rows));files.append(p)
        paths.append(files)
    outcome, receipts, native=s.project_private(tmp_path,paths,s.QWEN)
    assert [sum(map(len,r)) for r in outcome]==[436]*4
    assert native==[80]*4 and all(len(h)==5 for h in receipts)
    assert SECRET not in json.dumps((outcome,receipts,native))
    evidence=provenance(s.QWEN)
    for role in evidence["roles"]:role["native_json"]=80
    raw=s.derive_archive(tmp_path,paths,s.QWEN,*SOURCE,evidence)
    assert SECRET.encode() not in raw
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        assert all(SECRET.encode() not in z.read(name) for name in z.namelist())
    assert s.verify_archive(raw,s.QWEN,*SOURCE)["raw_regraded_privately"] is True
    p=paths[0][0]; original=p.read_bytes(); rows=original.splitlines()
    row=json.loads(rows[0]);row["ok"]=not row["ok"]
    p.write_bytes(s.canonical(row)+b"\n".join(rows[1:])+b"\n")
    with pytest.raises(ValueError,match="regrade"):
        s.project_private(tmp_path,paths,s.QWEN)
    p.write_bytes(original)
    p.write_bytes(b"\n".join([rows[0],rows[0],*rows[2:]])+b"\n")
    with pytest.raises(ValueError,match="invalid private outcome"):
        s.project_private(tmp_path,paths,s.QWEN)
    p.write_bytes(b"\n".join(rows[:-1])+b"\n")
    with pytest.raises(ValueError,match="count"):
        s.project_private(tmp_path,paths,s.QWEN)
    p.write_bytes(original)
    link=tmp_path/"linked.jsonl";link.symlink_to(p)
    bad=copy.deepcopy(paths);bad[0][0]=link
    with pytest.raises(ValueError,match="within scratch"):
        s.project_private(tmp_path,bad,s.QWEN)
    bad=copy.deepcopy(paths);bad[1][0]=bad[0][0]
    with pytest.raises(ValueError,match="duplicate"):
        s.project_private(tmp_path,bad,s.QWEN)


def test_atomic_same_directory_and_existing_or_race_failure(tmp_path,monkeypatch,checked):
    cohort, _, raw=checked
    final=tmp_path/f"{cohort}-scores.zip"
    result=s.publish_checked(raw,final,cohort,*SOURCE)
    assert final.read_bytes()==raw and result=={"bytes":len(raw),"sha256":s.sha(raw)}
    assert (final.stat().st_mode & 0o777)==0o600 and list(tmp_path.iterdir())==[final]
    with pytest.raises(ValueError):
        s.publish_checked(raw,final,cohort,*SOURCE)
    final.unlink()
    original=s.rename_fresh
    def race(fd,staged,output):
        final.write_text("existing")
        original(fd,staged,output)
    monkeypatch.setattr(s,"rename_fresh",race)
    with pytest.raises(OSError):
        s.publish_checked(raw,final,cohort,*SOURCE)
    assert final.read_text()=="existing" and list(tmp_path.iterdir())==[final]


def test_failed_directory_fsync_removes_only_own_output(tmp_path,monkeypatch):
    raw=s.archive_bytes(members(s.QWEN)); final=tmp_path/f"{s.QWEN}-scores.zip"
    original=os.fsync
    calls=0
    def failure(fd):
        nonlocal calls
        calls+=1
        if calls==2:raise OSError("synthetic directory sync failure")
        original(fd)
    monkeypatch.setattr(s.os,"fsync",failure)
    with pytest.raises(OSError):
        s.publish_checked(raw,final,s.QWEN,*SOURCE)
    assert list(tmp_path.iterdir())==[]


def test_controlled_recipe_pins_and_calibration_contrast_rejected():
    for change in (
        lambda p:p["roles"][5]["artifact"].update(sha256=H),
        lambda p:p["roles"][1].update(bits_per_parameter=4.0),
        lambda p:p["roles"][2].update(packed_sha256=p["roles"][1]["packed_sha256"]),
        lambda p:p["roles"][4].update(artifact=p["roles"][3]["artifact"]),
        lambda p:p["roles"][5].update(native_json=0),
        lambda p:p["generation"]["layouts"]["k"].update(assignment_sha256=H),
        lambda p:p["generation"]["pair_counts"]["k"].update(changed_nonquantized_tensors=1),
        lambda p:p["generation"].update(no_reported_coverage_gaps=False),
        lambda p:p["generation"].update(matrix_completion_verified=False),
        lambda p:p["generation"].update(matrix_tensor_count=0),
    ):
        p=provenance(s.CONTROLLED);change(p)
        with pytest.raises(ValueError):
            s.validate_provenance(s.CONTROLLED,p)


def test_paired_contrast_orientation_and_exact_constant_intervals():
    all_pass=[[True]*n for n in s.COUNTS]
    all_fail=[[False]*n for n in s.COUNTS]
    roles=[all_pass,all_fail,all_pass,all_pass,all_fail,all_pass]
    r=s.analyze(s.CONTROLLED,roles)
    for name,expected in (("k_cal_minus_none",100),("iq_cal_minus_none",-100),
                         ("iq_minus_k_interaction",-200),("reference_repeat_minus_reference",0)):
        assert r["contrasts"][name]["macro_pp"]==expected
        assert r["contrasts"][name]["suite_pp"]==[expected]*5
        assert r["contrasts"][name]["macro_interval_pp"]==[expected]*2
        assert r["contrasts"][name]["suite_interval_pp"]==[[expected]*2]*5
    assert r["conditions"][1]["correct"]==0
    assert r["conditions"][1]["suites"][0]["lost"]==120
    r=s.analyze(s.QWEN,[all_pass,all_fail,all_pass,all_fail])
    assert [x["retention_pct"] for x in r["conditions"]]==[100,0,100,0]
    assert r["contrasts"]["1"]["macro_pp"]==-100


def test_normalized_client_optional_and_invalid_values():
    row = {"prompt_tokens": None, "completion_tokens": None, "finish": None, "tool_calls": []}
    for args in (None, [], {}, 3, "text", {"__unparsed__": "text"}):
        s.normalized_row({**row, "tool_calls": [{"name": "", "arguments": args}]})
    for change in ({"prompt_tokens": True}, {"completion_tokens": -1}, {"finish": {}},
                   {"finish": SECRET}, {"tool_calls": [None]}, {"tool_calls": [{"name": 3, "arguments": {}}]},
                   {"tool_calls": [{"name": "x", "arguments": {}, "extra": SECRET}]}):
        with pytest.raises(ValueError):
            s.normalized_row({**row, **change})


def test_private_read_inode_swap_fifo_hardlink_and_nested_symlink(tmp_path, monkeypatch):
    p = tmp_path / "raw"
    p.write_bytes(b"data")
    assert s.strict_read(p, tmp_path, 10) == b"data"
    hard = tmp_path / "hard"
    os.link(p, hard)
    with pytest.raises(ValueError):
        s.strict_read(p, tmp_path,10)
    hard.unlink()
    fifo = tmp_path / "fifo"
    os.mkfifo(fifo)
    with pytest.raises(ValueError):
        s.strict_read(fifo,tmp_path,10)
    child = tmp_path / "child"; child.mkdir()
    alias = tmp_path / "alias"; alias.symlink_to(child, target_is_directory=True)
    (child/"raw").write_bytes(b"data")
    with pytest.raises((OSError,ValueError)):
        s.strict_read(alias/"raw",tmp_path,10)
    original = s.checked_read
    def swap(fd, cap):
        result=original(fd,cap)
        p.rename(tmp_path/"old")
        p.write_bytes(b"evil")
        return result
    monkeypatch.setattr(s,"checked_read",swap)
    with pytest.raises(ValueError,match="changed"):
        s.strict_read(p,tmp_path,10)


def test_output_path_swap_and_owned_cleanup(tmp_path,monkeypatch,checked):
    cohort,_,raw=checked
    directory=tmp_path/"capture";directory.mkdir()
    final=directory/f"{cohort}-scores.zip"
    original=s.rename_fresh
    def swap(fd,stage,name):
        directory.rename(tmp_path/"prior")
        directory.mkdir()
        (directory/name).write_text("not ours")
        original(fd,stage,name)
    monkeypatch.setattr(s,"rename_fresh",swap)
    with pytest.raises(ValueError,match="directory changed"):
        s.publish_checked(raw,final,cohort,*SOURCE)
    assert final.read_text()=="not ours"
    assert list((tmp_path/"prior").iterdir())==[]


def test_fsync_failure_preserves_replaced_output(tmp_path,monkeypatch,checked):
    cohort,_,raw=checked
    final=tmp_path/f"{cohort}-scores.zip"
    original=os.fsync
    def fail(fd):
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            final.rename(tmp_path/"original")
            final.write_text("not ours")
            raise OSError("synthetic fsync failure")
        original(fd)
    import stat
    monkeypatch.setattr(s.os,"fsync",fail)
    with pytest.raises(OSError):
        s.publish_checked(raw,final,cohort,*SOURCE)
    assert final.read_text()=="not ours"
