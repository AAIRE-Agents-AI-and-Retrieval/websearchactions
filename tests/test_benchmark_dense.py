"""Dense selector and paired significance tests. No network: the embedding client is faked."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from click.testing import CliRunner

from wsa.benchmark.dense import EMBEDDING_MODEL, DenseSelector, docs_hash
from wsa.benchmark.evaluation import holm, paired_randomization
from wsa.cli.bench import bench


class FakeErr(Exception):
    def __init__(self, status):
        self.status_code = status


class FakeEmbeddings:
    VOCAB = ["pizza", "bike", "news"]

    def __init__(self, fail_first=0, status=429):
        self.calls, self.fail, self.status = 0, fail_first, status

    def create(self, model, input):
        self.calls += 1
        if self.fail > 0:
            self.fail -= 1
            raise FakeErr(self.status)
        data = [SimpleNamespace(index=i, embedding=[float(w in t.lower()) + 0.01 for w in self.VOCAB])
                for i, t in enumerate(input)]
        return SimpleNamespace(data=data[::-1])  # out of order on purpose


class FakeClient:
    def __init__(self, **kw):
        self.embeddings = FakeEmbeddings(**kw)


DOCS = [
    {"site_id": "a1", "domain": "a.com", "text": "pizza oven"},
    {"site_id": "a2", "domain": "a.com", "text": "pizza recipes"},
    {"site_id": "b1", "domain": "b.com", "text": "bike repair"},
    {"site_id": "c1", "domain": "c.com", "text": "daily news"},
]


def test_dense_rank_cache_leakage_and_retry(tmp_path):
    client = FakeClient(fail_first=2)
    sel = DenseSelector(DOCS, cache_dir=str(tmp_path), client=client, batch_size=2, sleep=lambda s: None)
    assert not sel.cached and client.embeddings.calls >= 4  # 2 failures + 2 batches
    rows = sel.rank([{"query_id": "q", "text": "bike"},
                     {"query_id": "g", "text": "pizza", "source_site_id": "a1"}], 2)
    q = [r for r in rows if r["query_id"] == "q"]
    assert q[0]["site_id"] == "b1" and q[0]["rank"] == 1 and q[0]["model"] == "octen-embedding-8b"
    assert {r["site_id"] for r in rows if r["query_id"] == "g"}.isdisjoint({"a1", "a2"})
    c2 = FakeClient()
    sel2 = DenseSelector(DOCS, cache_dir=str(tmp_path), client=c2)
    assert sel2.cached and c2.embeddings.calls == 0
    assert sel2.rank([{"query_id": "q", "text": "bike"}], 1)[0]["site_id"] == "b1"


def test_dense_tie_break_and_hard_error():
    sel = DenseSelector(DOCS, client=FakeClient())
    rows = sel.rank([{"query_id": "q", "text": "pizza"}], 2)
    assert [r["site_id"] for r in rows] == ["a1", "a2"]  # equal scores: site_id order
    with pytest.raises(FakeErr):
        DenseSelector(DOCS, client=FakeClient(fail_first=1, status=400))


def test_paired_randomization_and_holm():
    a = {f"q{i}": 1.0 for i in range(20)}
    b = {f"q{i}": 0.0 for i in range(20)}
    assert paired_randomization(a, b, n=2000) < 0.01
    assert paired_randomization(a, a) == 1.0
    na = {f"q{i}": float(i % 2) for i in range(20)}
    nb = {f"q{i}": float((i + 1) % 2) for i in range(20)}
    assert paired_randomization(na, nb, n=2000) > 0.5
    assert paired_randomization(a, b, n=500, seed=3) == paired_randomization(a, b, n=500, seed=3)
    out = holm({"x": 0.01, "y": 0.04, "z": 0.03})
    assert out["x"] == (0.03, True)
    assert out["z"] == (0.06, False)
    assert out["y"] == (0.06, False)  # monotone: not below the previous adjusted value


def test_cli_compare(tmp_path):
    docs = tmp_path / "docs.jsonl"
    docs.write_text("".join(json.dumps({"site_id": s, "core_reasons": ["popular"]}) + "\n" for s in "ab"))
    j = tmp_path / "j.jsonl"
    j.write_text("".join(json.dumps({"query_id": f"q{i}", "site_id": "a", "label": 2}) + "\n" for i in range(12)))
    good, bad = tmp_path / "bm25.jsonl", tmp_path / "dense.jsonl"
    for path, sid in ((good, "a"), (bad, "b")):
        path.write_text("".join(
            json.dumps({"query_id": f"q{i}", "site_id": sid, "rank": 1}) + "\n" for i in range(12)))
    res = CliRunner().invoke(bench, ["compare", str(good), str(bad), "--judgments", str(j),
                                     "--docs", str(docs), "--n-perm", "500"])
    assert res.exit_code == 0, res.output
    assert "== all" in res.output and "== core:popular" in res.output
    assert "p_holm=" in res.output and "ndcg@10" in res.output


def _many_docs(n):
    return [{"site_id": f"s{i:03d}", "domain": f"d{i}.com", "text": f"doc {i} " + ["pizza", "bike", "news"][i % 3]}
            for i in range(n)]


def test_chunked_resume_skips_existing_chunks(tmp_path, capsys):
    docs = _many_docs(10)
    ref = DenseSelector(docs, client=FakeClient(), batch_size=2).matrix  # no cache: plain path
    c1 = FakeClient()
    sel = DenseSelector(docs, cache_dir=str(tmp_path), client=c1, batch_size=2, chunk_docs=4)
    assert c1.embeddings.calls == 5 and (ref == sel.matrix).all()
    assert "chunk 3/3 done" in capsys.readouterr().err
    # simulate a crash: remove final cache, keep chunks 0 and 1
    for f in list(tmp_path.glob("*.npy")) + list(tmp_path.glob("*.ids.json")):
        f.unlink()
    cd = tmp_path / f"{sel.docs_key}-c4"
    cd.mkdir()
    for c in range(2):
        np.save(cd / f"chunk_{c:05d}.npy", ref[c * 4:(c + 1) * 4])
    c2 = FakeClient()
    sel2 = DenseSelector(docs, cache_dir=str(tmp_path), client=c2, batch_size=2, chunk_docs=4)
    assert c2.embeddings.calls == 1  # only the last chunk (2 docs, one batch)
    assert (ref == sel2.matrix).all() and not sel2.cached
    assert not cd.exists()
    c3 = FakeClient()
    assert DenseSelector(docs, cache_dir=str(tmp_path), client=c3, chunk_docs=4).cached
    assert c3.embeddings.calls == 0


def test_old_single_file_cache_loads(tmp_path):
    m = np.arange(12, dtype=np.float32).reshape(4, 3)
    stem = f"{EMBEDDING_MODEL}-{docs_hash(DOCS)}"
    np.save(tmp_path / f"{stem}.npy", m)
    (tmp_path / f"{stem}.ids.json").write_text(json.dumps([d["site_id"] for d in DOCS]))
    c = FakeClient()
    sel = DenseSelector(DOCS, cache_dir=str(tmp_path), client=c)
    assert sel.cached and c.embeddings.calls == 0 and (sel.matrix == m).all()
