import importlib.util
import json
import pathlib
from types import SimpleNamespace

from wsa.coverage import read_query_rule_label, read_site_ids

_spec = importlib.util.spec_from_file_location(
    "r4_llm_queries", pathlib.Path(__file__).parents[1] / "scripts" / "r4_llm_queries.py"
)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


class FakeClient:
    """Answers per call from a list (per prompt substring); records the calls."""

    def __init__(self, answers):
        self.answers = answers  # marker in prompt -> list of raw outputs (popped per call)
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        prompt = kwargs["messages"][1]["content"]
        self.calls.append(kwargs)
        for marker, outs in self.answers.items():
            if marker in prompt:
                out = outs.pop(0) if len(outs) > 1 else outs[0]
                return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=out))])
        raise RuntimeError("no answer")


def test_parse_queries_validation():
    assert mod.parse_queries('{"queries": ["fahrräder", "e-bike zubehör"]}') == ["fahrräder", "e-bike zubehör"]
    assert mod.parse_queries('{"queries": ["a", "b c d e f g"]}') is None
    assert mod.parse_queries('{"queries": ["a", ""]}') is None
    assert mod.parse_queries('{"queries": ["a", "A"]}') is None
    assert mod.parse_queries('{"queries": ["a"]}') is None
    assert mod.parse_queries("not json") is None


def test_build_prompt_truncates_and_skips_empty():
    rec = {"website_title": "T", "website_main_content": "x" * 5000, "language": "de"}
    prompt = mod.build_prompt(rec)
    assert "x" * 3000 in prompt and "x" * 3001 not in prompt
    assert mod.build_prompt({"website_title": "None", "website_main_content": None}) is None


def test_main_retry_and_failure_lines(tmp_path):
    ids = tmp_path / "ids.txt"
    ids.write_text("s1\ns2\ns3\ns4\ns5\n", encoding="utf-8")
    shard = tmp_path / "fetched" / "shard_00000"
    shard.mkdir(parents=True)
    recs = [
        {"site_id": "s1", "website_title": "ALPHA", "language": "de"},
        {"site_id": "s2", "website_title": "BETA"},
        {"site_id": "s3", "website_title": "GAMMA"},
        {"site_id": "s4", "website_title": "None"},
    ]
    (shard / "search_actions.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8"
    )
    client = FakeClient(
        {
            "ALPHA": ['{"queries": ["tisch", "stuhl holz"]}'],
            "BETA": ["garbage", '{"queries": ["a", "b"]}'],  # retry succeeds
            "GAMMA": ["garbage"],  # fails twice
        }
    )
    out = tmp_path / "out.txt"
    args = ["--site-ids", str(ids), "--input-dir", str(tmp_path / "fetched"), "--output", str(out)]
    assert mod.main(args, client=client) == 0
    text = out.read_text(encoding="utf-8")
    assert read_query_rule_label(str(out)) == "llm_site_lang"
    assert mod.PROMPT_SHA256 in text
    assert "# no usable query s3" in text and "# no content s4" in text and "# no record s5" in text
    assert read_site_ids(str(out)) == [("s1", ["tisch", "stuhl holz"]), ("s2", ["a", "b"])]
    assert all(c["temperature"] == 0 for c in client.calls)
    assert len(client.calls) == 1 + 2 + 2
