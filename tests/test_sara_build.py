from sara.common import compact_record


def _rec(genre, works=True):
    return {"id": "x", "llm_annotation": {"website_genre": genre, "search_works": works}}


def test_compact_record_maps_off_list_genre():
    out = compact_record(_rec("Music, Film & Video"))
    assert out["llm_annotation"]["website_genre"] == "Music, Radio, Film & Video"
    assert compact_record(_rec("Reference & Documentation"))["llm_annotation"]["website_genre"] == (
        "Wikis, Reference & Documentation"
    )


def test_compact_record_keeps_list_genre_and_drops_broken_search():
    assert compact_record(_rec("Real Estate"))["llm_annotation"]["website_genre"] == "Real Estate"
    assert compact_record(_rec("Real Estate", works=False)) is None
