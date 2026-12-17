import os

from wsa.env import load_env_file
from wsa.text import normalize_text, normalize_text_keep_paths, normalize_whitespace_lower


def test_load_env_file_sets_new_and_keeps_existing(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text('# comment\nWSA_TEST_NEW="hello"\nWSA_TEST_OLD=from_file\n')
    monkeypatch.delenv("WSA_TEST_NEW", raising=False)
    monkeypatch.setenv("WSA_TEST_OLD", "from_env")
    try:
        load_env_file(str(env))
        assert os.environ["WSA_TEST_NEW"] == "hello"
        assert os.environ["WSA_TEST_OLD"] == "from_env"
    finally:
        os.environ.pop("WSA_TEST_NEW", None)


def test_load_env_file_missing_is_noop(tmp_path):
    load_env_file(str(tmp_path / "nope.env"))


def test_normalizers():
    assert normalize_text("Visit https://x.org/a NOW, &amp; Go!") == "visit now go"
    assert normalize_text_keep_paths("https://x.org/a-b, C!") == "x.org/a-b c"
    assert normalize_whitespace_lower("  A   B\n") == "a b"
    assert normalize_text(None) == ""
    assert normalize_text_keep_paths("") == ""
    assert normalize_whitespace_lower(None) == ""
