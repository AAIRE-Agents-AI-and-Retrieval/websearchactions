import pytest

from sara.common import get_source_url, load_sara_config, write_json_file


def test_get_source_url_accepts_base_url(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    write_json_file(
        tmp_path / ".sara" / "config.json",
        {"source_url": "https://example.org/sara"},
    )

    assert get_source_url() == "https://example.org/sara/"


def test_get_source_url_normalizes_registry_file_url(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    write_json_file(
        tmp_path / ".sara" / "config.json",
        {"source_url": "https://example.org/sara/registry.json"},
    )

    assert get_source_url() == "https://example.org/sara/"


def test_get_source_url_rejects_non_url_value(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    write_json_file(
        tmp_path / ".sara" / "config.json",
        {"source_url": "registry.json"},
    )

    with pytest.raises(Exception) as exc_info:
        get_source_url()

    assert "Invalid SARA source_url" in str(exc_info.value)


def test_load_sara_config_removes_legacy_sync_url(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    write_json_file(
        tmp_path / ".sara" / "config.json",
        {
            "source_url": "https://example.org/sara/registry.json",
            "sync_url": "https://example.org/sara/feedback/",
        },
    )

    assert load_sara_config() == {"source_url": "https://example.org/sara/registry.json"}


def test_get_source_url_normalizes_feedback_endpoint_to_base_url(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    write_json_file(
        tmp_path / ".sara" / "config.json",
        {"source_url": "https://example.org/sara/v1/feedback/sync"},
    )

    assert get_source_url() == "https://example.org/sara/"
