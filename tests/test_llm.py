import json
import time
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from wsa.cli import llm as llm_mod


def _setup(tmp_path, monkeypatch, n=3, shards=("shard_0000",)):
    monkeypatch.setattr(llm_mod, "DATASETS_FOLDER", str(tmp_path))
    monkeypatch.setattr(llm_mod, "load_env_file", lambda *a, **k: None)
    monkeypatch.setenv("INNKUBE_API_KEY", "k")
    monkeypatch.setenv("INNKUBE_BASE_URL", "http://localhost:1")
    monkeypatch.delenv("MODEL", raising=False)
    for shard in shards:
        d = tmp_path / "p" / "fetched" / shard
        d.mkdir(parents=True)
        with open(d / "search_actions.jsonl", "w") as f:
            for i in range(n):
                rec = {"id": i, "url_template_fetch_ok": True, "fetch_status": "ok"}
                f.write(json.dumps(rec) + "\n")
            f.write(json.dumps({"id": "bad", "url_template_fetch_ok": False}) + "\n")


def _patch_client(monkeypatch, behavior, calls):
    def create(**kwargs):
        calls.append(kwargs)
        return behavior(kwargs)

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(llm_mod, "OpenAI", lambda **kw: client)


def _ok(kwargs):
    msg = SimpleNamespace(content='{"description": "x"}')
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


def _boom(kwargs):
    time.sleep(0.02)
    raise RuntimeError("HTTP 400")


def _out(tmp_path, shard="shard_0000"):
    return tmp_path / "p" / "llm_annotated" / shard / "search_actions.jsonl"


def _run(*args):
    return CliRunner().invoke(llm_mod.llm, ["p", "--workers", "2", *args])


def test_model_defaults_to_env(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, n=1)
    calls = []
    _patch_client(monkeypatch, _ok, calls)
    monkeypatch.setenv("MODEL", "my/model")
    assert _run().exit_code == 0
    assert calls[0]["model"] == "my/model"


def test_model_fallback_and_flag(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, n=1)
    calls = []
    _patch_client(monkeypatch, _ok, calls)
    assert _run().exit_code == 0
    assert calls[0]["model"] == llm_mod.DEFAULT_LLM_MODEL
    monkeypatch.setenv("MODEL", "env/model")
    calls.clear()
    assert _run("--model", "cli/model", "--output-subdir", "o2").exit_code == 0
    assert calls[0]["model"] == "cli/model"


def test_fail_fast_writes_nothing(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, n=100)
    calls = []
    _patch_client(monkeypatch, _boom, calls)
    res = _run()
    assert res.exit_code != 0
    assert "all failed" in res.output
    assert not _out(tmp_path).exists()
    assert len(calls) < 100


def test_atomic_write_no_partial(tmp_path):
    target = tmp_path / "d" / "f.jsonl"
    with pytest.raises(TypeError):
        llm_mod._write_jsonl(str(target), [{"a": 1}, {"b": object()}])
    assert not target.exists()
    assert not list((tmp_path / "d").glob("*"))
    llm_mod._write_jsonl(str(target), [{"a": 1}])
    assert target.read_text() == '{"a": 1}\n'


def test_retry_errors_keeps_good(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, n=4)

    def flaky(kwargs):
        content = kwargs["messages"][1]["content"]
        if '"id": 1' in content or '"id": 3' in content:
            raise RuntimeError("transient")
        return _ok(kwargs)

    calls = []
    _patch_client(monkeypatch, flaky, calls)
    res = _run()
    assert res.exit_code == 0, res.output
    rows = [json.loads(line) for line in _out(tmp_path).read_text().splitlines()]
    assert [bool(r.get("llm_annotation_error")) for r in rows] == [False, True, False, True]
    assert "ok=2 error=2" in res.output

    calls.clear()
    assert _run().exit_code == 0 and not calls  # no flag: shard skipped

    _patch_client(monkeypatch, _ok, calls)
    res = _run("--retry-errors")
    assert res.exit_code == 0, res.output
    assert len(calls) == 2
    rows = [json.loads(line) for line in _out(tmp_path).read_text().splitlines()]
    assert [r["id"] for r in rows] == [0, 1, 2, 3]
    assert not any("llm_annotation_error" in r for r in rows)
    assert all(r["llm_annotation"]["description"] == "x" for r in rows)
    assert "ok=4 error=0" in res.output


def test_resolve_endpoint_named_and_legacy():
    from wsa.endpoints import resolve_endpoint

    env = {"FAU_API_KEY": "f", "API_KEY": "legacy", "BASE_URL": "http://x"}
    assert resolve_endpoint("fau", environ=env) == ("f", "https://hub.nhr.fau.de/api/llmgw/v1")
    assert resolve_endpoint("fau", api_key="k", base_url="http://y", environ=env) == ("k", "http://y")
    assert resolve_endpoint(None, environ=env) == ("legacy", "http://x")


def test_unparseable_output_is_error_and_retried(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, n=3)

    def garbled(kwargs):
        if '"id": 1' in kwargs["messages"][1]["content"]:
            msg = SimpleNamespace(content="not json at all")
            return SimpleNamespace(choices=[SimpleNamespace(message=msg)])
        return _ok(kwargs)

    calls = []
    _patch_client(monkeypatch, garbled, calls)
    res = _run()
    assert res.exit_code == 0, res.output
    rows = [json.loads(line) for line in _out(tmp_path).read_text().splitlines()]
    assert rows[1]["llm_annotation"] is None
    assert rows[1]["llm_annotation_error"] == "unparseable JSON output"
    assert "ok=2 error=1" in res.output

    # Shards written before this fix have llm_annotation null but no error key.
    del rows[1]["llm_annotation_error"]
    _out(tmp_path).write_text("".join(json.dumps(r) + "\n" for r in rows))
    calls.clear()
    _patch_client(monkeypatch, _ok, calls)
    res = _run("--retry-errors")
    assert res.exit_code == 0, res.output
    assert len(calls) == 1
    assert "ok=3 error=0" in res.output
