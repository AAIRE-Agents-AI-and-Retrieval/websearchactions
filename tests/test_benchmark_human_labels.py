"""Human labelling tool: sampling, label loop (fake input), kappa. No network, no real data."""

import json

import pytest
from click.testing import CliRunner

from wsa.benchmark import humanlabels as H
from wsa.benchmark import judges as J
from wsa.benchmark.io import read_jsonl, write_jsonl
from wsa.cli.bench import bench

QUERIES = {}
POOL = []
DOCS = {}
for i in range(30):
    qid = f"{'r' if i < 15 else 'g'}{i}"
    QUERIES[qid] = {"query_id": qid, "text": f"query {i}", "source": "real" if i < 15 else "generated"}
    for j in range(3):
        sid = f"s{i}_{j}"
        POOL.append({"query_id": qid, "site_id": sid})
        DOCS[sid] = {"site_id": sid, "domain": f"d{i}.example", "url": f"https://d{i}.example/{j}",
                     "title": f"Title {i}", "meta_description": "meta", "genre": "shop", "topics": ["t1", "t2"],
                     "items": ["i1"], "description": "desc " * 1000}
QUERIES["r0"]["text_en"] = "english zero"
QUERIES["r1"]["text_en"] = "query 1"  # same as text: not shown twice


def test_sample_deterministic_and_stratified():
    a, got = H.draw_sample(POOL, QUERIES, 10, seed=3)
    b, _ = H.draw_sample(POOL, QUERIES, 10, seed=3)
    c, _ = H.draw_sample(POOL, QUERIES, 10, seed=4)
    assert a == b and a != c
    assert got == {"real": 5, "generated": 5}
    assert len({q for q, _ in a}) == 10  # one pair per query
    assert sum(QUERIES[q]["source"] == "real" for q, _ in a) == 5
    assert all({"query_id": q, "site_id": s} in POOL for q, s in a)


def test_sample_short_stratum():
    pool = [r for r in POOL if r["query_id"].startswith("r") or r["query_id"] in ("g15", "g16")]
    pairs, got = H.draw_sample(pool, QUERIES, 20, seed=0)
    assert got == {"real": 10, "generated": 2} and len(pairs) == 12


def test_label_sample_cli(tmp_path):
    pool, qs, out = tmp_path / "pool.jsonl", tmp_path / "q.jsonl", tmp_path / "sample.jsonl"
    write_jsonl(pool, POOL)
    write_jsonl(qs, QUERIES.values())
    args = ["label-sample", "--pool", str(pool), "--queries", str(qs), "--n", "10", "--seed", "1", "--out", str(out)]
    assert CliRunner().invoke(bench, args).exit_code == 0
    first = out.read_text()
    meta = json.loads((tmp_path / "sample.jsonl.meta.json").read_text())
    assert meta["seed"] == 1 and meta["n"] == 10 and len(meta["pool_sha256"]) == 64
    assert str(tmp_path) not in json.dumps(meta)
    assert CliRunner().invoke(bench, args).exit_code == 0
    assert out.read_text() == first
    assert set(next(iter(read_jsonl(out)))) == {"query_id", "site_id"}


def run_loop(pairs, out, keys):
    it = iter(keys)
    lines = []

    def fake_input(prompt):
        lines.append(prompt)
        try:
            return next(it)
        except StopIteration:
            raise EOFError from None

    stats = H.label_loop(pairs, DOCS, QUERIES, str(out), input_fn=fake_input, output_fn=lines.append)
    return stats, "\n".join(lines)


def test_label_loop_back_quit_resume(tmp_path):
    out = tmp_path / "human.jsonl"
    pairs = [("r0", "s0_0"), ("r1", "s1_0"), ("g15", "s15_0"), ("g16", "s16_0")]
    stats, text = run_loop(pairs, out, ["2", "1", "b", "3", "q"])
    assert stats["labelled"] == 3
    rows = list(read_jsonl(out))
    assert rows[0] == {"query_id": "r0", "site_id": "s0_0", "label": 2, "judge": "human"}
    assert [r["label"] for r in rows] == [2, 1, 3]  # relabel of r1 appended
    # blind and faithful: judge-prompt pieces shown, nothing about source/selector/LLM labels
    assert "english zero" in text and text.count("Query (English)") == 1
    assert "https://d0.example/0" in text
    assert J.LABEL_DEFINITIONS in text
    assert J.render_site(DOCS["s0_0"]) in text and "..." in text  # truncated like the judges
    for banned in ("real", "generated", "selector", "ensemble", "raw", "source"):
        assert banned not in text.lower().replace("(English)", "").replace("research", ""), banned
    assert "1/4" in text and "3/4" in text
    # resume: r0 and r1 are labelled; r1's last label (3) wins; continue with the rest
    stats, text = run_loop(pairs, out, ["s", "0"])
    assert "=== 3/4" in text and stats == {"labelled": 1, "skipped": 1}
    assert [(r["query_id"], r["label"]) for r in read_jsonl(out)][-1] == ("g16", 0)
    stats, text = run_loop(pairs, out, [])  # only the skipped pair is asked again; EOF quits
    assert "g15" not in text or "query 15" in text
    assert stats["labelled"] == 0


def test_label_loop_back_at_start_and_bad_key(tmp_path):
    out = tmp_path / "human.jsonl"
    _, text = run_loop([("r0", "s0_0")], out, ["b", "x", "1"])
    assert "Nothing to go back to." in text and "Unknown key." in text
    assert [r["label"] for r in read_jsonl(out)] == [1]


def test_label_loop_truncated_last_line(tmp_path):
    out = tmp_path / "human.jsonl"
    out.write_text('{"query_id":"r0","site_id":"s0_0","label":2,"judge":"human"}\n{"query_id":"r1')
    run_loop([("r0", "s0_0"), ("r1", "s1_0")], out, ["1"])
    assert [r["label"] for r in read_jsonl(out)] == [2, 1]


def test_kappa_hand_computed():
    # binary: po=3/4, pe=.5*.25+.5*.75=.5 -> 0.5
    assert H.cohen_kappa([0, 0, 1, 1], [0, 1, 1, 1], (0, 1)) == pytest.approx(0.5)
    h, j = [0, 1, 2, 3, 3], [0, 1, 2, 3, 2]
    assert H.cohen_kappa(h, j, range(4)) == pytest.approx(0.56 / 0.76)  # po=.8, pe=.24
    assert H.cohen_kappa(h, j, range(4), "quadratic") == pytest.approx(56 / 61)
    assert H.cohen_kappa([0, 3], [3, 0], range(4)) == pytest.approx(-1.0)
    assert H.cohen_kappa([1, 1], [1, 1], range(4)) != H.cohen_kappa([1, 1], [1, 1], range(4))  # NaN


def test_kappa_report_and_cli(tmp_path):
    human = [{"query_id": "q", "site_id": f"s{i}", "label": lab, "judge": "human"} for i, lab in enumerate([0, 1, 2, 3, 3])]
    human.append({"query_id": "q", "site_id": "only_human", "label": 1, "judge": "human"})
    jud = [{"query_id": "q", "site_id": f"s{i}", "label": lab, "judge": "ensemble-majority",
            "raw": {"a": lab, "b": 0}} for i, lab in enumerate([0, 1, 2, 3, 2])]
    jud.append({"query_id": "q", "site_id": "only_judge", "label": 1, "judge": "ensemble-majority", "raw": {"a": 1}})
    rep = H.kappa_report(human, jud, n_boot=200)
    assert (rep["n_human"], rep["n_judgments"], rep["n_common"]) == (6, 6, 5)
    p = rep["pooled"]
    assert p["graded_unweighted"]["kappa"] == pytest.approx(0.56 / 0.76)
    assert p["graded_quadratic"]["kappa"] == pytest.approx(56 / 61)
    assert p["binary"]["kappa"] != p["binary"]["kappa"] or p["binary"]["n"] == 5  # human/judge agree on >=1: NaN ok
    assert rep["judges"]["a"]["graded_unweighted"]["kappa"] == pytest.approx(0.56 / 0.76)
    assert rep["judges"]["b"]["graded_unweighted"]["kappa"] == pytest.approx(0.0)  # constant rater
    hp, jp = tmp_path / "h.jsonl", tmp_path / "j.jsonl"
    write_jsonl(hp, human)
    write_jsonl(jp, jud)
    res = CliRunner().invoke(bench, ["kappa", "--human", str(hp), "--judgments", str(jp)])
    assert res.exit_code == 0 and "pooled" in res.output and "pairs in both 5" in res.output


def test_kappa_ci_brackets_estimate():
    a = [0, 1, 2, 3] * 25
    b = [x if i % 5 else (x + 1) % 4 for i, x in enumerate(a)]
    r = H.kappa_with_ci(a, b, range(4), n_boot=1000, seed=0)
    assert r["ci_lo"] < r["kappa"] < r["ci_hi"] and r["n"] == 100
    assert r == H.kappa_with_ci(a, b, range(4), n_boot=1000, seed=0)


def test_judge_prompt_unchanged_by_refactor():
    doc = DOCS["s0_0"]
    p = J.render_prompt("query 0", doc)
    assert J.render_site(doc) in p and J.LABEL_DEFINITIONS in p
    # the E18 judgments were made with this prompt; resumes check the hash
    assert J.PROMPT_SHA256 == "8dde95f511d2a72671a86556374338153881386d9967cd7610ad31c2453c1fc5"
