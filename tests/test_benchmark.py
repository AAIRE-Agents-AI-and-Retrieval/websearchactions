import json

from click.testing import CliRunner

from wsa.benchmark.docs import build_site_document, iter_site_documents
from wsa.benchmark.evaluation import bootstrap_ci, evaluate_run, ndcg_at_k, pool, recall_at_k
from wsa.benchmark.selectors import BM25Selector
from wsa.cli.bench import bench


def _rec(sid, title, desc, topics, reasons=("random",)):
    return {
        "site_id": sid, "registrable_domain": f"{sid}.example", "website_url": f"https://{sid}.example/",
        "website_title": title, "website_description": "", "core_reasons": list(reasons),
        "llm_annotation": {"website_genre": "Other", "topics": topics, "items": [], "description": desc},
    }


RECS = [
    _rec("a", "Pizza Place", "Recipes and pizza ovens", ["pizza", "cooking"]),
    _rec("b", "Bike Shop", "Bicycles and repair parts", ["bicycle", "repair"], ["popular"]),
    _rec("c", "Daily News", "Politics and world news", ["news"]),
    {"site_id": "d", "llm_annotation": None},
]


def _write_shards(tmp_path):
    d = tmp_path / "shard_0"
    d.mkdir()
    with open(d / "search_actions.jsonl", "w") as f:
        for r in RECS + [RECS[0]]:  # duplicate a
            f.write(json.dumps(r) + "\n")
    return str(tmp_path / "shard_*" / "search_actions.jsonl")


def test_docs_skip_unannotated_and_dedup(tmp_path):
    docs = list(iter_site_documents(_write_shards(tmp_path)))
    assert [d["site_id"] for d in docs] == ["a", "b", "c"]
    assert "Pizza Place" in docs[0]["text"] and docs[1]["core_reasons"] == ["popular"]
    assert build_site_document(RECS[3]) is None


def test_bm25_ranks_relevant_first(tmp_path):
    docs = list(iter_site_documents(_write_shards(tmp_path)))
    rows = BM25Selector(docs).rank(
        [{"query_id": "q1", "text": "bicycle repair"}, {"query_id": "q2", "text": "zzz"}], 2
    )
    assert [r["site_id"] for r in rows if r["query_id"] == "q1"][0] == "b"
    assert rows[0]["rank"] == 1 and rows[0]["selector"] == "bm25"
    assert not [r for r in rows if r["query_id"] == "q2"]


def test_metrics():
    labels = {"a": 2, "b": 1, "c": 0}
    assert ndcg_at_k(["a", "b"], labels) == 1.0
    assert ndcg_at_k(["c", "a"], labels) < 1.0
    assert recall_at_k(["a"], labels, 5) == 0.5
    assert pool([{"q": ["a", "b"]}, {"q": ["b", "c"]}], 1) == {"q": ["a", "b"]}
    mean, lo, hi = bootstrap_ci([1.0, 0.0, 1.0, 0.0], n_boot=200)
    assert lo <= mean <= hi
    res = evaluate_run({"q": ["a"]}, {"q": labels, "empty": {"a": 0}}, n_boot=50)
    assert res["ndcg@10"]["n_queries"] == 1


def test_cli_docs_run_eval(tmp_path):
    shards = _write_shards(tmp_path)
    r = CliRunner()
    docs, runf, q, j = (str(tmp_path / n) for n in ("docs.jsonl", "run.jsonl", "q.txt", "j.jsonl"))
    assert "3 site documents" in r.invoke(bench, ["docs", "--shards", shards, "--out", docs]).output
    (tmp_path / "q.txt").write_text("pizza oven\nbicycle\n")
    res = r.invoke(bench, ["run", "--selector", "bm25", "--docs", docs, "--queries", q, "--out", runf])
    assert res.exit_code == 0, res.output
    (tmp_path / "j.jsonl").write_text(
        json.dumps({"query_id": "q1", "site_id": "a", "label": 2}) + "\n"
        + json.dumps({"query_id": "q2", "site_id": "b", "label": 1}) + "\n"
    )
    res = r.invoke(bench, ["eval", "--run", runf, "--judgments", j, "--docs", docs])
    assert res.exit_code == 0, res.output
    assert json.loads(res.output)["all"]["ndcg@10"]["mean"] == 1.0
    res = r.invoke(bench, ["pool", "--run", runf, "--out", str(tmp_path / "p.jsonl")])
    assert res.exit_code == 0


def test_generated_query_excludes_source_domain():
    from wsa.benchmark.selectors import BM25Selector

    docs = [
        {"site_id": "a1", "domain": "a.com", "text": "vegan makeup shop"},
        {"site_id": "a2", "domain": "a.com", "text": "vegan makeup blog"},
        {"site_id": "b1", "domain": "b.com", "text": "vegan makeup store"},
    ]
    sel = BM25Selector(docs)
    q_real = {"query_id": "q1", "text": "vegan makeup"}
    q_gen = {"query_id": "g1", "text": "vegan makeup", "source_site_id": "a1"}
    assert {r["site_id"] for r in sel.rank([q_real], 10)} == {"a1", "a2", "b1"}
    assert [r["site_id"] for r in sel.rank([q_gen], 10)] == ["b1"]


def _homepage_shards(tmp_path):
    d = tmp_path / "shard_0"
    d.mkdir()
    recs = [
        {"site_id": "a", "website_main_content": "x" * 3000, "llm_annotation": {"description": "SECRET"}},
        {"site_id": "b", "website_main_content": None},
        {"site_id": "zz", "website_main_content": "not in base"},
    ]
    with open(d / "search_actions.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    return str(tmp_path / "shard_*" / "search_actions.jsonl")


def test_homepage_documents(tmp_path):
    from wsa.benchmark.docs import iter_homepage_documents

    base = [
        {"site_id": "b", "domain": "b.x", "language": "de", "language_raw": "de-AT", "title": "T",
         "meta_description": "M", "genre": "G", "topics": ["t"], "items": ["i"], "description": "SECRET", "text": "old"},
        {"site_id": "a", "domain": "a.x", "language": None, "title": "A", "genre": "G",
         "description": "SECRET", "text": "old"},
    ]
    docs = list(iter_homepage_documents(base, _homepage_shards(tmp_path)))
    assert [d["site_id"] for d in docs] == ["b", "a"]  # base order, no extra sites
    b, a = docs
    assert b["text"] == "T\nM" and b["main_content_chars"] == 0  # empty main text kept
    assert b["language"] == "de" and b["language_raw"] == "de-AT" and b["domain"] == "b.x"
    assert a["text"] == "A\n" + "x" * 1500 and a["main_content_chars"] == 3000
    assert all("SECRET" not in d["text"] and "description" not in d and "genre" not in d for d in docs)


def test_docs_cli_homepage(tmp_path):
    base = tmp_path / "base.jsonl"
    base.write_text(json.dumps({"site_id": "a", "title": "A", "text": "old"}) + "\n")
    out = tmp_path / "o.jsonl"
    res = CliRunner().invoke(bench, ["docs", "--representation", "homepage", "--base", str(base),
                                     "--shards", _homepage_shards(tmp_path), "--out", str(out)])
    assert res.exit_code == 0 and "0 with empty" in res.output
    assert json.loads(out.read_text())["text"].startswith("A\nxxx")


def test_qbs_documents(tmp_path):
    from wsa.benchmark.docs import iter_qbs_documents

    base = [
        {"site_id": "b", "domain": "b.x", "language": "de", "title": "T", "meta_description": "M",
         "genre": "G", "description": "SECRET", "text": "old"},
        {"site_id": "a", "domain": "a.x", "title": "A", "description": "SECRET", "text": "old"},
    ]
    qbs = [{"site_id": "a", "sampled_text": "r1 s1\nr2 s2"}, {"site_id": "zz", "sampled_text": "x"},
           {"site_id": "b", "sampled_text": ""}]
    docs = list(iter_qbs_documents(base, qbs))
    assert [d["site_id"] for d in docs] == ["b", "a"]
    b, a = docs
    assert b["text"] == "T\nM" and b["sampled_chars"] == 0 and b["language"] == "de"
    assert a["text"] == "A\nr1 s1\nr2 s2" and a["sampled_chars"] == 11
    assert all("SECRET" not in d["text"] and "genre" not in d for d in docs)


def test_docs_cli_qbs_needs_inputs(tmp_path):
    res = CliRunner().invoke(bench, ["docs", "--representation", "qbs", "--out", str(tmp_path / "o.jsonl")])
    assert res.exit_code != 0 and "needs --base and --qbs" in res.output


def test_dense_client_has_request_timeout(monkeypatch):
    from wsa.benchmark import dense

    monkeypatch.setenv("INNKUBE_API_KEY", "x")
    monkeypatch.setenv("INNKUBE_BASE_URL", "http://localhost:1/v1")
    client = dense.make_client()
    assert client.timeout == dense.REQUEST_TIMEOUT
