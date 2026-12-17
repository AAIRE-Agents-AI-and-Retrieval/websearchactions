import gzip
import json
import re
from pathlib import Path

import pytest

from wsa.cli.extract import process

FIXTURES = Path(__file__).parent / "fixtures"
NQUADS = sorted((FIXTURES / "nquads").glob("*.nq"))


def _read_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _wdc_style(text):
    """Drop underscores from blank-node labels.

    The extractor's N-Quad regex only accepts ``_:[a-zA-Z0-9]+`` (as in real WDC
    dumps), but the hand-written fixtures use labels such as ``_:stringcase_action``.
    """
    return re.sub(r"_:([A-Za-z0-9_]+)", lambda m: "_:" + m.group(1).replace("_", ""), text)


def test_fixtures_present():
    assert NQUADS, "no N-Quads fixtures found"


@pytest.mark.parametrize("nq_path", NQUADS, ids=lambda p: p.stem)
def test_extractor_matches_expected(nq_path, tmp_path):
    expected_path = FIXTURES / "expected" / f"{nq_path.stem}.jsonl"
    assert expected_path.exists(), f"missing expected output for {nq_path.name}"

    input_path = tmp_path / f"{nq_path.stem}.gz"
    with gzip.open(input_path, "wt", encoding="utf-8") as handle:
        handle.write(_wdc_style(nq_path.read_text(encoding="utf-8")))

    entities_path = tmp_path / "entities" / "entities.json.gz"
    output_path = tmp_path / "results" / "search_actions.jsonl"
    entities_path.parent.mkdir()

    process(str(input_path), str(entities_path), str(output_path))

    actual = _read_jsonl(output_path)
    expected = _read_jsonl(expected_path)
    assert len(actual) == len(expected)
    assert actual == expected
