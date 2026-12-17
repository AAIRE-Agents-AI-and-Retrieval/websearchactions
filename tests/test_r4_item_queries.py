import importlib.util
import json
import pathlib

from wsa.coverage import read_query_rule_label, read_site_ids

_spec = importlib.util.spec_from_file_location(
    "r4_item_queries", pathlib.Path(__file__).parents[1] / "scripts" / "r4_item_queries.py"
)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def test_clean_candidate():
    assert mod.clean_candidate("  Ritual Box subscription. ") == "Ritual Box subscription"
    assert mod.clean_candidate("Aburaage (deep-fried tofu)") == "Aburaage (deep-fried tofu)"
    assert mod.clean_candidate("Products") is None
    assert mod.clean_candidate("") is None
    assert mod.clean_candidate("one two three four five six seven") is None
    assert mod.clean_candidate("Küchenmöbel,") == "Küchenmöbel"


def test_item_queries_fallback_to_topics_and_dedup():
    ann = {"items": ["services", "Lip products", "lip products!"], "topics": ["vegan beauty"]}
    assert mod.item_queries(ann) == ["Lip products", "vegan beauty"]
    assert mod.item_queries({"items": ["a"], "topics": None}) == ["a"]
    assert mod.item_queries({}) == []


def test_main_writes_same_order_with_missing(tmp_path):
    ids = tmp_path / "ids.txt"
    ids.write_text("s1\told\told two\ns2\ns3\ns4\n", encoding="utf-8")
    shard = tmp_path / "ann" / "shard_00000"
    shard.mkdir(parents=True)
    recs = [
        {"site_id": "s3", "llm_annotation": {"items": ["x y", "z"]}},
        {"site_id": "s1", "llm_annotation": {"items": ["bikes", "helmets"]}},
        {"site_id": "s4", "llm_annotation": {"items": ["home"], "topics": []}},
        {"site_id": "other", "llm_annotation": {"items": ["q", "r"]}},
    ]
    (shard / "search_actions.jsonl").write_text(
        "\n".join(json.dumps(r) for r in recs) + "\n{broken", encoding="utf-8"
    )
    out = tmp_path / "out.txt"
    args = ["--site-ids", str(ids), "--annotation-dir", str(tmp_path / "ann"), "--output", str(out)]
    assert mod.main(args) == 0
    assert read_query_rule_label(str(out)) == "items"
    text = out.read_text(encoding="utf-8")
    assert "# missing s2" in text and "# no usable query s4" in text
    assert read_site_ids(str(out)) == [
        ("s1", ["bikes", "helmets"]),
        ("s3", ["x y", "z"]),
    ]
