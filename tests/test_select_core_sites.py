import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "select_core_sites", Path(__file__).resolve().parents[1] / "scripts" / "select_core_sites.py"
)
core = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(core)


def test_popular_cap_keeps_highest_record_count():
    rows = [("a", "x.com", 5), ("b", "x.com", 9), ("c", "x.com", 1), ("d", "y.com", 2), ("e", "z.com", 7)]
    keep = core.select_popular(rows, {"x.com": 1, "y.com": 2}, cap=2)
    assert keep == {"a", "b", "d"}


def test_random_sample_is_deterministic_and_order_free():
    ids = [f"s{i}" for i in range(100)]
    a = core.select_random(ids, 10, seed=1)
    b = core.select_random(list(reversed(ids)), 10, seed=1)
    assert a == b and len(a) == 10
    assert core.select_random(ids, 1000, seed=1) == set(ids)


def test_load_tranco_plain(tmp_path):
    p = tmp_path / "t.csv"
    p.write_text("1,Google.com\n2,example.org\n", encoding="utf-8")
    assert core.load_tranco(p) == {"google.com": 1, "example.org": 2}
