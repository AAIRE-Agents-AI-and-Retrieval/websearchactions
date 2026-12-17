"""Rerank selector and judge runner. No network: rerank and chat clients are faked."""

import json
import threading
from types import SimpleNamespace

import pytest

from wsa.benchmark import judges as J
from wsa.benchmark.io import load_resumable, read_jsonl, read_run
from wsa.benchmark.rerank import RerankSelector, candidate_union

DOCS = [
    {"site_id": "a1", "domain": "a.com", "text": "pizza oven", "title": "A", "description": "pizza"},
    {"site_id": "a2", "domain": "a.com", "text": "pizza recipes", "title": "A2", "description": "pizza"},
    {"site_id": "b1", "domain": "b.com", "text": "bike repair", "title": "B", "description": "bikes"},
    {"site_id": "c1", "domain": "c.com", "text": "daily news", "title": "C", "description": "news"},
]
QUERIES = [
    {"query_id": "q1", "text": "bike"},
    {"query_id": "q2", "text": "pizza"},
    {"query_id": "g1", "text": "pizza", "source_site_id": "a1"},
]


class FakeErr(Exception):
    def __init__(self, status):
        self.status_code = status


class FakeRerank:
    """Score = number of query words in the document; fails `fail` times first."""

    def __init__(self, fail=0, status=503):
        self.calls, self.fail, self.status = [], fail, status
        self.lock = threading.Lock()

    def rerank(self, model, query, documents, instruction):
        with self.lock:
            self.calls.append((query, list(documents), instruction))
            if self.fail > 0:
                self.fail -= 1
                raise FakeErr(self.status)
        return [sum(w in d for w in query.split()) + 0.1 * len(d) / 100 for d in documents]


def test_candidate_union_order_and_depth():
    runs = [{"q": ["x", "y", "z"]}, {"q": ["z", "w"], "r": ["v"]}]
    assert candidate_union(runs, depth=2) == {"q": ["x", "y", "z", "w"], "r": ["v"]}


def test_rerank_ordering_leakage_and_retry():
    cands = {"q1": ["c1", "a1", "b1"], "q2": ["c1", "b1", "a2", "a1"], "g1": ["a1", "a2", "b1", "c1"]}
    client = FakeRerank(fail=2)
    sel = RerankSelector(DOCS, cands, client=client, batch_docs=2, sleep=lambda s: None)
    rows = sel.rank(QUERIES, k=3)
    by = {}
    for r in rows:
        by.setdefault(r["query_id"], []).append(r)
    assert by["q1"][0]["site_id"] == "b1" and [r["rank"] for r in by["q1"]] == [1, 2, 3]
    # equal top scores: a2 ("pizza recipes" longer) > a1 by the length term
    assert [r["site_id"] for r in by["q2"][:2]] == ["a2", "a1"]
    assert {r["site_id"] for r in by["g1"]}.isdisjoint({"a1", "a2"})  # leakage rule
    assert all(r["selector"] == "rerank" and r["model"] == "qwen3-reranker-4b" for r in rows)
    assert all(c[2] for c in client.calls)  # instruction always sent
    assert max(len(c[1]) for c in client.calls) <= 2  # batching


def test_rerank_non_retryable_raises():
    sel = RerankSelector(DOCS, {"q1": ["a1"]}, client=FakeRerank(fail=1, status=400), sleep=lambda s: None)
    with pytest.raises(FakeErr):
        sel.rank([QUERIES[0]], 1)


def test_rerank_resume_skips_done_queries_and_repairs_cut_line(tmp_path):
    cands = {"q1": ["c1", "b1"], "q2": ["a1", "b1"], "g1": ["b1", "c1"]}
    out = tmp_path / "rerank.jsonl"
    c1 = FakeRerank()
    RerankSelector(DOCS, cands, client=c1).rank_to_file(QUERIES[:1], 2, str(out))
    assert [q for q, _, _ in c1.calls] == ["bike"]
    with open(out, "a") as f:
        f.write('{"query_id": "q2", "site_')  # crash mid-line
    c2 = FakeRerank()
    stats = RerankSelector(DOCS, cands, client=c2).rank_to_file(QUERIES, 2, str(out))
    assert stats["skipped_done"] == 1 and stats["queries"] == 2
    assert [q for q, _, _ in c2.calls] == ["pizza", "pizza"]  # q2 and g1 only; q1 not asked again
    run = read_run(out)
    assert set(run) == {"q1", "q2", "g1"} and run["q1"][0] == "b1"
    c3 = FakeRerank()
    assert RerankSelector(DOCS, cands, client=c3).rank_to_file(QUERIES, 2, str(out))["queries"] == 0
    assert c3.calls == []


def test_load_resumable_truncates_bad_tail(tmp_path):
    p = tmp_path / "x.jsonl"
    p.write_text('{"a": 1}\n{"a": 2}\n{"a": 3')
    assert load_resumable(p, lambda r: r["a"]) == {1, 2}
    assert p.read_text() == '{"a": 1}\n{"a": 2}\n'
    assert load_resumable(tmp_path / "missing.jsonl", lambda r: r) == set()


# ---- judges


def test_vote_majority_and_median():
    assert J.vote([3, 2, 3]) == 3
    assert J.vote([0, 0, 1]) == 0
    assert J.vote([0, 3, 1]) == 1  # all differ -> median
    assert J.vote([3, 1, 2]) == 2
    assert J.vote([2]) == 2


@pytest.mark.parametrize("text,label", [
    ('{"label": 2}', 2), ('```json\n{"label": 3}\n```', 3), ("2", 2), ('{"label": "1"}', 1),
    ('Reasoning... {"label": 0}', 0), ('{"label": 5}', None), ("", None), ("label: maybe", None),
    ("I would say 2 or 3", None), ('{"label": true}', None),
])
def test_parse_label(text, label):
    assert J.parse_label(text) == label


def test_prompt_has_no_leaky_fields():
    doc = dict(DOCS[0], site_id="SECRET_SITE", meta_description="m", genre="g", topics=["t"], items=["i"],
               core_reasons=["popular"], url="https://a.com/")
    p = J.render_prompt("pizza", doc)
    assert "SECRET_SITE" not in p and "popular" not in p and "bm25" not in p
    assert "a.com" in p and "pizza" in p and '{"label"' in p
    assert len(J.PROMPT_SHA256) == 64


class FakeChat:
    """answers[model] is a function prompt -> content; records calls."""

    def __init__(self, answers, errors=None):
        self.answers, self.errors = answers, dict(errors or {})
        self.calls = []
        self.lock = threading.Lock()
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, model, messages, temperature, max_tokens):
        with self.lock:
            self.calls.append(model)
            if self.errors.get(model):
                self.errors[model] -= 1
                raise FakeErr(503)
        content = self.answers[model](messages[0]["content"])
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
                               usage=SimpleNamespace(prompt_tokens=10, completion_tokens=2))


JUDGES3 = {"j1": ("fau", "m1"), "j2": ("fau", "m2"), "j3": ("fau", "m3")}
DOCMAP = {d["site_id"]: d for d in DOCS}
QMAP = {q["query_id"]: q for q in QUERIES}
PAIRS = [("q1", "b1"), ("q1", "c1"), ("q2", "a1")]


def _label_by_domain(mapping):
    return lambda prompt: next((f'{{"label": {v}}}' for k, v in mapping.items() if f"Domain: {k}" in prompt), "?")


def test_judge_run_vote_schema_and_resume(tmp_path):
    answers = {"m1": _label_by_domain({"b.com": 3, "c.com": 0, "a.com": 1}),
               "m2": _label_by_domain({"b.com": 2, "c.com": 0, "a.com": 3}),
               "m3": _label_by_domain({"b.com": 3, "c.com": 1, "a.com": 2})}
    out = tmp_path / "judgments.jsonl"
    chat = FakeChat(answers, errors={"m2": 1})
    r = J.JudgeRunner(DOCMAP, QMAP, clients={"fau": chat}, judges=JUDGES3, sleep=lambda s: None)
    stats = r.run(PAIRS[:2], str(out))
    assert stats["judged"] == 2 and len(chat.calls) == 7  # 6 + one retried 503
    rows = {(x["query_id"], x["site_id"]): x for x in read_jsonl(out)}
    assert rows[("q1", "b1")] == {"query_id": "q1", "site_id": "b1", "label": 3, "judge": "ensemble-majority",
                                  "raw": {"j1": 3, "j2": 2, "j3": 3}}
    assert rows[("q1", "c1")]["label"] == 0
    meta = json.loads((tmp_path / "judgments.jsonl.meta.json").read_text())
    assert meta["prompt_sha256"] == J.PROMPT_SHA256
    # resume: only the new pair is asked
    chat2 = FakeChat(answers)
    stats2 = J.JudgeRunner(DOCMAP, QMAP, clients={"fau": chat2}, judges=JUDGES3).run(PAIRS, str(out))
    assert stats2["skipped_done"] == 2 and len(chat2.calls) == 3
    assert [x["label"] for x in read_jsonl(out) if x["site_id"] == "a1"] == [2]  # all differ -> median


def test_judge_parse_failure_logged_not_zero_and_retried(tmp_path):
    bad = {"n": 0}

    def flaky(prompt):
        bad["n"] += 1
        return "no idea"

    answers = {"m1": lambda p: '{"label": 2}', "m2": flaky, "m3": lambda p: '{"label": 2}'}
    out = tmp_path / "j.jsonl"
    chat = FakeChat(answers)
    stats = J.JudgeRunner(DOCMAP, QMAP, clients={"fau": chat}, judges=JUDGES3, parse_retries=1).run(
        PAIRS[:1], str(out))
    assert stats.get("judged", 0) == 0 and stats["failed_parse"] == 1
    assert bad["n"] == 2  # one parse retry
    assert not out.exists() or out.read_text() == ""
    fails = list(read_jsonl(tmp_path / "j.jsonl.failures.jsonl"))
    assert fails[0]["judge"] == "j2" and fails[0]["error"] == "parse" and fails[0]["response"] == "no idea"
    # next run: cached labels of j1, j3 reused; only j2 asked again
    answers["m2"] = lambda p: '{"label": 1}'
    chat2 = FakeChat(answers)
    J.JudgeRunner(DOCMAP, QMAP, clients={"fau": chat2}, judges=JUDGES3).run(PAIRS[:1], str(out))
    assert chat2.calls == ["m2"]
    assert next(read_jsonl(out))["label"] == 2


def test_judge_refuses_resume_with_other_prompt(tmp_path, monkeypatch):
    answers = {m: (lambda p: '{"label": 1}') for m in ("m1", "m2", "m3")}
    out = tmp_path / "j.jsonl"
    J.JudgeRunner(DOCMAP, QMAP, clients={"fau": FakeChat(answers)}, judges=JUDGES3).run(PAIRS[:1], str(out))
    monkeypatch.setattr(J, "PROMPT_SHA256", "0" * 64)
    with pytest.raises(RuntimeError, match="prompt_sha256"):
        J.JudgeRunner(DOCMAP, QMAP, clients={"fau": FakeChat(answers)}, judges=JUDGES3).run(PAIRS, str(out))


def test_judge_api_error_after_retries_is_logged(tmp_path):
    answers = {m: (lambda p: '{"label": 1}') for m in ("m1", "m2", "m3")}
    chat = FakeChat(answers, errors={"m3": 99})
    out = tmp_path / "j.jsonl"
    stats = J.JudgeRunner(DOCMAP, QMAP, clients={"fau": chat}, judges=JUDGES3, max_retries=2,
                          sleep=lambda s: None).run(PAIRS[:1], str(out))
    assert stats["failed_FakeErr"] == 1 and chat.calls.count("m3") == 3
    assert "FakeErr" in next(read_jsonl(tmp_path / "j.jsonl.failures.jsonl"))["error"]


# ---- judge a new run against an existing judged pool (E23)


def _run_file(path, rows):
    path.write_text("".join(json.dumps({"query_id": q, "site_id": s, "rank": r}) + "\n" for q, s, r in rows))
    return path


def _cli_files(tmp_path):
    docs = tmp_path / "docs.jsonl"
    docs.write_text("".join(json.dumps(d) + "\n" for d in DOCS))
    queries = tmp_path / "queries.jsonl"
    queries.write_text("".join(json.dumps(q) + "\n" for q in QUERIES))
    return docs, queries


def _args(docs, queries, out, *extra):
    return ["judge", "--docs", str(docs), "--queries", str(queries), "--out", str(out), *extra]


def _invoke(*args):
    from click.testing import CliRunner

    from wsa.cli.bench import bench

    return CliRunner().invoke(bench, list(args))


def _use_fake_judges(monkeypatch, chat):
    """CLI builds JudgeRunner itself: give it the 3 fake judges and the fake client."""
    from wsa.benchmark import dense

    monkeypatch.setattr(dense, "make_client", lambda endpoint: chat)
    orig = J.JudgeRunner.__init__

    def init(self, docs_, queries_, **kw):
        orig(self, docs_, queries_, judges=JUDGES3, **kw)

    monkeypatch.setattr(J.JudgeRunner, "__init__", init)


def test_run_pairs_depth_and_unjudged(tmp_path):
    run = _run_file(tmp_path / "r.jsonl", [("q1", "b1", 1), ("q1", "c1", 2), ("q1", "a1", 3), ("q2", "a1", 1)])
    assert J.run_pairs(run, 2) == [("q1", "b1"), ("q1", "c1"), ("q2", "a1")]
    out = tmp_path / "j.jsonl"
    assert J.unjudged(J.run_pairs(run, 2), out) == J.run_pairs(run, 2)  # no file yet
    out.write_text(json.dumps({"query_id": "q1", "site_id": "b1", "label": 1}) + "\n")
    assert J.unjudged(J.run_pairs(run, 2), out) == [("q1", "c1"), ("q2", "a1")]


def test_cli_judge_run_sends_only_unjudged_pairs(tmp_path, monkeypatch):
    answers = {m: (lambda p: '{"label": 2}') for m in ("m1", "m2", "m3")}
    docs, queries = _cli_files(tmp_path)
    out = tmp_path / "j.jsonl"
    J.JudgeRunner(DOCMAP, QMAP, clients={"fau": FakeChat(answers)}, judges=JUDGES3).run(PAIRS[:2], str(out))
    run = _run_file(tmp_path / "new.jsonl", [("q1", "b1", 1), ("q1", "c1", 2), ("q2", "a1", 1), ("q2", "a2", 11)])
    chat = FakeChat(answers)
    _use_fake_judges(monkeypatch, chat)
    res = _invoke(*_args(docs, queries, out, "--run", str(run)))
    assert res.exit_code == 0, res.output
    assert len(chat.calls) == 3  # only (q2, a1) x 3 judges; done pairs and rank 11 are not sent
    assert {(r["query_id"], r["site_id"]) for r in read_jsonl(out)} == {("q1", "b1"), ("q1", "c1"), ("q2", "a1")}
    assert len(list(read_jsonl(str(out) + ".raw.jsonl"))) == 6 + 3  # appended


def test_cli_judge_dry_run_sends_nothing(tmp_path, monkeypatch):
    from wsa.benchmark import dense

    def boom(endpoint):
        raise AssertionError("network client created")

    monkeypatch.setattr(dense, "make_client", boom)
    docs, queries = _cli_files(tmp_path)
    run = _run_file(tmp_path / "new.jsonl", [("q1", "b1", 1), ("q2", "a1", 1)])
    out = tmp_path / "j.jsonl"
    res = _invoke(*_args(docs, queries, out, "--run", str(run), "--dry-run"))
    assert res.exit_code == 0, res.output
    assert "2 new pairs" in res.output
    assert not out.exists() and not (tmp_path / "j.jsonl.meta.json").exists()


def test_cli_judge_run_refuses_other_prompt(tmp_path, monkeypatch):
    answers = {m: (lambda p: '{"label": 1}') for m in ("m1", "m2", "m3")}
    docs, queries = _cli_files(tmp_path)
    out = tmp_path / "j.jsonl"
    J.JudgeRunner(DOCMAP, QMAP, clients={"fau": FakeChat(answers)}, judges=JUDGES3).run(PAIRS[:1], str(out))
    monkeypatch.setattr(J, "PROMPT_SHA256", "0" * 64)
    chat = FakeChat(answers)
    _use_fake_judges(monkeypatch, chat)
    run = _run_file(tmp_path / "new.jsonl", [("q1", "c1", 1)])
    for extra in ([], ["--dry-run"]):
        res = _invoke(*_args(docs, queries, out, "--run", str(run), *extra))
        assert res.exit_code != 0 and "prompt_sha256" in res.output
    assert not chat.calls and len(list(read_jsonl(out))) == 1


def test_cli_judge_needs_exactly_one_source(tmp_path):
    docs, queries = _cli_files(tmp_path)
    res = _invoke(*_args(docs, queries, tmp_path / "j.jsonl"))
    assert res.exit_code != 0 and "exactly one" in res.output
