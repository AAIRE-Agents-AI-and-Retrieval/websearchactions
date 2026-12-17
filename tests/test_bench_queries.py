import importlib.util
import json
import pathlib
from collections import Counter
from types import SimpleNamespace

ROOT = pathlib.Path(__file__).parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


real = _load("bench_real_queries")
gen = _load("bench_generated_queries")
manifest = _load("bench_query_manifest")


# ---- real queries -------------------------------------------------------------------------------

def test_drop_reason_rules():
    assert real.drop_reason("cheap flights", intent="Navigational") == "intent:Navigational"
    assert real.drop_reason("best reads", intent="Abstain") == "intent:Abstain"
    assert real.drop_reason("www,craiglist") == "url_or_domain"
    assert real.drop_reason("idverify.irs.gov refund") == "url_or_domain"
    assert real.drop_reason("gooogle login now") == "access_word"
    assert real.drop_reason("vizio tv remote app", "Transactional", "https://www.vizio.com/x") == "names_click_domain"
    assert real.drop_reason("free algebra solver", "Transactional", "https://www.mathway.com/") is None
    assert real.drop_reason("why do leaves fall") is None


def _write_raw(tmp_path):
    fw = tmp_path / "raw" / "fedweb2014"
    oi = tmp_path / "raw" / "orcas_i"
    fw.mkdir(parents=True)
    oi.mkdir(parents=True)
    (fw / "queryterms_fedweb2014.txt").write_text("7011\tVera Pavlova\n7012\tfoo.com bar\n7013\tthe raven\n")
    lines = ["qid\tquery\tdid\turl\tlabel_manual\tdata_split"]
    for i in range(20):
        lines.append(f"{i}\tquery number {i}\tD{i}\thttps://example{i}.org/\tFactual\ttest")
    lines.append("100\tvizio remote\tD\thttps://www.vizio.com/\tTransactional\ttest")
    lines.append("101\tfacebook\tD\thttps://www.facebook.com/\tNavigational\ttest")
    lines.append("102\tThe Raven\tD\thttps://a.org/\tFactual\ttest")
    (oi / "ORCAS-I-gold.tsv").write_text("\n".join(lines) + "\n")


def test_real_main_counts_and_seed(tmp_path):
    _write_raw(tmp_path)
    out = tmp_path / "q.jsonl"
    args = ["--raw-dir", str(tmp_path / "raw"), "--out", str(out), "--ids-out", str(tmp_path / "ids.txt"),
            "--n-orcas", "5", "--seed", "1"]
    assert real.main(args) == 0
    rows = [json.loads(ln) for ln in out.read_text().splitlines()]
    assert [r["query_id"] for r in rows[:2]] == ["real-fedweb14-7011", "real-fedweb14-7013"]
    assert len(rows) == 7 and all(r["source"] == "real" and r["language"] == "en" for r in rows)
    meta = json.loads((tmp_path / "q.jsonl.meta.json").read_text())
    c = meta["counts"]["orcas_i_gold"]
    assert c["drop:names_click_domain"] == 1 and c["drop:intent:Navigational"] == 1
    assert c["drop:duplicate"] == 1 and c["pool"] == 20
    ids = (tmp_path / "ids.txt").read_text()
    assert "query number" not in ids  # no query text in the frozen list
    out2 = tmp_path / "q2.jsonl"
    real.main(args[:3] + [str(out2)] + args[4:])
    assert out.read_text() == out2.read_text()


# ---- generated queries --------------------------------------------------------------------------

def test_validate():
    ok = '{"language": "de", "query": "vegane Kosmetik kaufen", "query_en": "buy vegan cosmetics"}'
    ans, reason = gen.validate(ok, "joliebeauty.co.uk")
    assert reason is None and ans == {"language": "de", "query": "vegane Kosmetik kaufen",
                                      "query_en": "buy vegan cosmetics"}
    bad = '{"language": "en", "query": "Jolie Beauty gothic makeup", "query_en": "x"}'
    assert "names the site" in gen.validate(bad, "joliebeauty.co.uk")[1]
    assert "URL" in gen.validate('{"language":"en","query":"see shop.com","query_en":"a"}', "x.org")[1]
    assert "itself" in gen.validate('{"language":"en","query":"prices on this site","query_en":"a"}', "x.org")[1]
    assert "ISO" in gen.validate('{"language":"German","query":"a","query_en":"a"}', "x.org")[1]
    assert "empty" in gen.validate('{"language":"en","query":"a","query_en":""}', "x.org")[1]
    assert gen.validate("nope", "x.org")[1] == "no JSON object"


def _cands(n_per_cell=6):
    out = []
    for cs in ("random", "popular"):
        for g in ("G1", "G2", "G3"):
            for i in range(n_per_cell):
                lang = ["en", "en", "en", "de", "fr", "und"][i % 6]
                out.append({"site_id": f"{cs}-{g}-{i}", "domain": f"{cs}{g}{i}.com".lower(), "genre": g,
                            "core_set": cs, "core_reasons": [cs], "record_language": lang,
                            "title": "t", "description": "d", "content": "c"})
    return out


def test_draw_stratified_and_seeded():
    cands = _cands()
    a = gen.draw(cands, ["G1", "G2", "G3"], 7, seed=3)
    assert a == gen.draw(cands, ["G1", "G2", "G3"], 7, seed=3)
    assert Counter(s["core_set"] for s in a) == {"random": 7, "popular": 7}
    per = Counter((s["core_set"], s["genre"]) for s in a)
    assert sorted(per.values()) == [2, 2, 2, 2, 3, 3]
    assert len({s["domain"] for s in a}) == len(a)


def test_draw_one_site_per_domain():
    cands = _cands()
    for c in cands:
        c["domain"] = "same.com" if c["genre"] == "G1" else c["domain"]
    drawn = gen.draw(cands, ["G1", "G2", "G3"], 6, seed=0)
    assert sum(1 for s in drawn if s["domain"] == "same.com") == 1


class FakeClient:
    def __init__(self, answers):
        self.answers = answers  # marker in prompt -> list of outputs (popped per call)
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        prompt = kwargs["messages"][1]["content"]
        for marker, outs in self.answers.items():
            if marker in prompt:
                out = outs.pop(0) if len(outs) > 1 else outs[0]
                return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=out))])
        raise RuntimeError("no answer")


def test_run_retry_with_reason_and_failures():
    sites = [dict(c) for c in _cands()[:3]]
    sites[0]["title"], sites[1]["title"], sites[2]["title"] = "ALPHA", "BETA", "GAMMA"
    sites[1]["domain"] = "betashop.com"
    good = '{"language": "en", "query": "cheap tables", "query_en": "cheap tables"}'
    client = FakeClient({
        "ALPHA": [good],
        "BETA": ['{"language": "en", "query": "Beta Shop tables", "query_en": "x"}', good],
        "GAMMA": ["garbage"],
    })
    rows, failures = gen.run(sites, client, "m", workers=2)
    assert [r["query_id"] for r in rows] == ["gen-0001", "gen-0002"]
    assert rows[1]["retried"] and rows[1]["source_site_id"] == sites[1]["site_id"]
    assert rows[0]["source"] == "generated" and rows[0]["text_en"] == "cheap tables"
    assert failures[0]["site_id"] == sites[2]["site_id"] and len(failures[0]["attempts"]) == 2
    retry_msgs = [c["messages"] for c in client.calls if len(c["messages"]) == 4]
    assert any("names the site" in m[3]["content"] for m in retry_msgs)
    assert all(c["temperature"] == 0 for c in client.calls) and len(client.calls) == 1 + 2 + 2


def test_generated_main_end_to_end(tmp_path):
    shard = tmp_path / "shard_00000"
    shard.mkdir()
    recs = []
    for i, cs in enumerate(["random", "popular", "random", "popular"]):
        recs.append({"site_id": f"s{i}", "registrable_domain": f"d{i}.com", "core_reasons": [cs],
                     "language": "de-DE" if i == 0 else None, "website_title": "T",
                     "website_main_content": "x " * 200,
                     "llm_annotation": {"website_genre": "Music, Film & Video", "description": "d"}})
    recs.append({"site_id": "short", "registrable_domain": "e.com", "core_reasons": ["random"],
                 "website_main_content": "short", "llm_annotation": {"website_genre": "Other", "description": "d"}})
    (shard / "search_actions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    client = FakeClient({"T": ['{"language": "de", "query": "Konzerte", "query_en": "concerts"}']})
    out = tmp_path / "g.jsonl"
    args = ["--shards", str(tmp_path / "shard_*" / "search_actions.jsonl"), "--out", str(out),
            "--ids-out", str(tmp_path / "ids.txt"), "--n-per-set", "52", "--seed", "0"]
    assert gen.main(args, client=client) == 0
    rows = [json.loads(ln) for ln in out.read_text().splitlines()]
    assert len(rows) == 4
    assert {r["source_genre"] for r in rows} == {"Music, Radio, Film & Video"}  # alias applied
    assert Counter(r["source_core_set"] for r in rows) == {"random": 2, "popular": 2}
    meta = json.loads((tmp_path / "g.jsonl.meta.json").read_text())
    assert meta["prompt_sha256"] == gen.PROMPT_SHA256 and meta["counts"]["eligible"] == 4
    assert meta["model"] == "gemma4-31b-it"


def test_unusable_site_no_retry():
    sites = [dict(_cands()[0], title="PARKED")]
    client = FakeClient({"PARKED": ['{"usable": false, "language": "en", "query": "", "query_en": ""}']})
    rows, failures = gen.run(sites, client, "m")
    assert rows == [] and failures[0]["kind"] == "unusable_site" and len(client.calls) == 1


# ---- manifest -----------------------------------------------------------------------------------

def test_manifest_merges_and_counts(tmp_path):
    rq = tmp_path / "queries_real.jsonl"
    gq = tmp_path / "queries_generated.jsonl"
    rq.write_text(json.dumps({"query_id": "real-a", "text": "a", "source": "real", "language": "en",
                              "subsource": "fedweb2014"}) + "\n")
    gq.write_text(json.dumps({"query_id": "gen-0001", "text": "b", "source": "generated", "language": "de",
                              "source_site_id": "s1", "text_en": "b", "source_genre": "Other",
                              "source_core_set": "random"}) + "\n")
    (tmp_path / "queries_real.jsonl.meta.json").write_text('{"seed": 1}')
    (tmp_path / "queries_generated.jsonl.meta.json").write_text('{"seed": 2}')
    out = tmp_path / "queries.jsonl"
    mf = tmp_path / "manifest.json"
    assert manifest.main(["--real", str(rq), "--generated", str(gq), "--out", str(out),
                          "--manifest", str(mf)]) == 0
    assert len(out.read_text().splitlines()) == 2
    m = json.loads(mf.read_text())
    assert m["counts"]["by_source"] == {"real": 1, "generated": 1}
    assert m["counts"]["generated"]["by_language"] == {"de": 1}
    assert m["inputs"]["real"]["meta"]["seed"] == 1
