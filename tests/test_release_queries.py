import importlib.util
import json
import pathlib

import pytest

ROOT = pathlib.Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location("release_queries", ROOT / "scripts" / "release_queries.py")
rq = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rq)

FEDWEB = "7011\tVera Pavlova\n7012\tsome  topic\n"
ORCAS = (
    "qid\tquery\tdid\turl\tlabel_manual\tdata_split\n"
    "55\tquicken loans arena\tD1\thttps://en.wikipedia.org/x\tFactual\ttest\n"
)


def _raw(tmp_path):
    raw = tmp_path / "raw"
    (raw / "fedweb2014").mkdir(parents=True)
    (raw / "orcas_i").mkdir()
    (raw / "fedweb2014" / "queryterms_fedweb2014.txt").write_text(FEDWEB, encoding="utf-8")
    (raw / "orcas_i" / "ORCAS-I-gold.tsv").write_text(ORCAS, encoding="utf-8")
    files = {
        "fedweb2014": {"path": "fedweb2014/queryterms_fedweb2014.txt", "url": "u1",
                       "sha256": rq._sha256_bytes(FEDWEB.encode())},
        "orcas_i_gold": {"path": "orcas_i/ORCAS-I-gold.tsv", "url": "u2",
                         "sha256": rq._sha256_bytes(ORCAS.encode())},
    }
    return raw, files


ROWS = [
    {"query_id": "real-fedweb14-7011", "text": "Vera Pavlova", "source": "real", "subsource": "fedweb2014"},
    {"query_id": "real-fedweb14-7012", "text": "some topic", "source": "real", "subsource": "fedweb2014"},
    {"query_id": "real-orcas-55", "text": "quicken loans arena", "source": "real",
     "subsource": "orcas_i_gold", "intent": "Factual", "click_domain": "en.wikipedia.org"},
    {"query_id": "gen-1", "text": "Kaufe Uhren", "text_en": "buy watches", "source": "generated"},
]


def test_strip_fill_round_trip(tmp_path):
    raw, files = _raw(tmp_path)
    stripped = rq.strip_rows(ROWS)
    assert all(r["text"] is None for r in stripped if r["source"] == "real")
    assert stripped[3] == ROWS[3]
    assert stripped[2]["intent"] == "Factual"
    blob = json.dumps(stripped)
    assert "Vera" not in blob and "quicken" not in blob
    assert rq.fill_rows(stripped, rq.resolve_texts(str(raw), files)) == ROWS


def test_strip_nulls_text_en_of_real_rows():
    out = rq.strip_rows([{"query_id": "real-orcas-1", "source": "real", "text": "a", "text_en": "a"}])
    assert out[0]["text"] is None and out[0]["text_en"] is None


def test_sha_mismatch_on_fill(tmp_path):
    raw, files = _raw(tmp_path)
    files["fedweb2014"]["sha256"] = "0" * 64
    with pytest.raises(rq.ReleaseError, match="sha256 mismatch"):
        rq.resolve_texts(str(raw), files)


class _Resp:
    def __init__(self, data):
        self.data = data

    def read(self):
        return self.data

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_fetch_skips_matching_and_rejects_bad_download(tmp_path):
    raw, files = _raw(tmp_path)

    def boom(url):
        raise AssertionError("no download expected")

    rq.fetch_raw(str(raw), files, opener=boom)
    files["fedweb2014"]["sha256"] = "0" * 64
    with pytest.raises(rq.ReleaseError, match="sha256 mismatch"):
        rq.fetch_raw(str(raw), files, opener=lambda url: _Resp(b"wrong"))


def test_unresolved_id_fails(tmp_path):
    raw, files = _raw(tmp_path)
    rows = rq.strip_rows(ROWS) + [{"query_id": "real-orcas-999", "text": None, "source": "real"}]
    with pytest.raises(rq.ReleaseError, match="real-orcas-999"):
        rq.fill_rows(rows, rq.resolve_texts(str(raw), files))
