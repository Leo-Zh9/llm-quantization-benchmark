import json
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import requests

from qrc import client, run


def test_http_error_keeps_server_message(monkeypatch):
    response = requests.Response()
    response.status_code = 400
    response._content = b'{"error":{"message":"request exceeds available context"}}'
    monkeypatch.setattr(client.requests, "post", lambda *a, **kw: response)
    with pytest.raises(RuntimeError, match="HTTP 400:.*exceeds available context"):
        client.chat([], 32)


def test_task_errors_stop_run_and_keep_diagnostics(tmp_path, monkeypatch):
    m = SimpleNamespace(slug="test", path=lambda q: tmp_path / q, server_args=[], chat_template_kwargs={})
    monkeypatch.setattr(run.llama, "server", lambda *a, **kw: nullcontext())
    monkeypatch.setattr(run, "load", lambda suite: [{"id": "one"}])
    monkeypatch.setattr(run, "SUITES", {"first": (lambda i: {"messages": [], "max_tokens": 2}, lambda i, r: True),
                                      "longctx": (lambda i: {"messages": [], "max_tokens": 32}, lambda i, r: True)})
    def chat(messages, max_tokens, *args):
        if max_tokens == 32:
            raise RuntimeError("context exhausted")
        return {"content": "ok"}
    monkeypatch.setattr(run, "chat", chat)
    completed = {}
    with pytest.raises(RuntimeError, match="test/BF16/longctx.*context exhausted"):
        run.run_tasks(m, "BF16", tmp_path, ["first", "longctx"], on_suite=completed.__setitem__)
    assert completed["first"]["score"] == 100
    assert "longctx" not in completed
    row = json.loads((tmp_path / "items/BF16/longctx.jsonl").read_text())
    assert row["id"] == "one" and row["ok"] is False
    assert row["error"] == "RuntimeError: context exhausted"
    assert not run._suite_complete(tmp_path / "items/BF16/longctx.jsonl", "longctx", None)
    assert run._suite_complete(tmp_path / "items/BF16/first.jsonl", "first", None)


def test_longctx_serializes_without_changing_requests(tmp_path, monkeypatch):
    m = SimpleNamespace(slug="test", path=lambda q: tmp_path / q, server_args=[], chat_template_kwargs={})
    monkeypatch.setattr(run.llama, "server", lambda *a, **kw: nullcontext())
    items = [{"id": "large", "prompt": "fixed prompt"}]
    monkeypatch.setattr(run, "load", lambda suite: items)
    monkeypatch.setattr(run, "SUITES", {"longctx": (lambda i: {"messages": [i["prompt"]], "max_tokens": 32}, lambda i, r: True)})
    def run_all(fn, inputs, workers):
        assert workers == 1
        assert inputs == items
        return [fn(i) for i in inputs]
    monkeypatch.setattr(run, "run_all", run_all)
    def chat(messages, max_tokens, *args):
        assert messages == ["fixed prompt"] and max_tokens == 32
        return {"content": "ok"}
    monkeypatch.setattr(run, "chat", chat)
    out = run.run_tasks(m, "BF16", tmp_path, ["longctx"])
    assert out["longctx"]["workers"] == 1


def test_task_archive_keeps_complete_scored_content(tmp_path, monkeypatch):
    m = SimpleNamespace(slug="test", path=lambda q: tmp_path / q,
                        server_args=[], chat_template_kwargs={})
    monkeypatch.setattr(run.llama, "server", lambda *a, **kw: nullcontext())
    monkeypatch.setattr(run, "load", lambda suite: [{"id": "one"}])
    content = "Answer: 42\n" + "x" * 2000
    monkeypatch.setattr(run, "SUITES", {
        "math": (lambda i: {"messages": [], "max_tokens": 768},
                 lambda i, r: r["content"] == content)
    })
    monkeypatch.setattr(run, "chat", lambda *args: {"content": content})
    result = run.run_tasks(m, "BF16", tmp_path, ["math"])
    row = json.loads((tmp_path / "items/BF16/math.jsonl").read_text())
    assert row["content"] == content
    assert row["content_chars"] == len(content)
    assert row["ok"] and result["math"]["score"] == 100
